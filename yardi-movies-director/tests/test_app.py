import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app  # noqa: E402
from engines import PreviewEngine  # noqa: E402
from registry import MODELS  # noqa: E402


@pytest.fixture
def client(tmp_path):
    app = create_app(out_dir=str(tmp_path), engine=PreviewEngine())
    return app.test_client()


def wait(client, job_id, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").get_json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_config_lists_all_free_models(client):
    cfg = client.get("/api/config").get_json()
    assert cfg["name"] == "Yardi Movies Director"
    assert [m["name"] for m in cfg["models"]] == [
        "Z-Image Turbo", "Qwen-Image-2512", "FLUX.2 klein 4B", "Wan 2.2", "LTX-2",
        "ACE-Step 1.5", "Kokoro", "LTX-Video",
    ]
    assert {m["kind"] for m in cfg["models"]} == {"image", "video", "music", "voice"}
    assert cfg["plan"] == {"price": 0, "credits": "unlimited", "subscription": None}


def test_image_generation_end_to_end(client):
    res = client.post("/api/generate", json={"model": "z-image-turbo", "prompt": "a red kite", "count": 2, "seed": 7})
    assert res.status_code == 202
    jobs = res.get_json()["jobs"]
    assert [j["seed"] for j in jobs] == [7, 8]
    done = wait(client, jobs[0]["id"])
    assert done["status"] == "done" and done["media"] == "image"
    media = client.get(f"/media/{done['file']}")
    assert media.status_code == 200 and media.data[:4] == b"\x89PNG"


def test_video_generation_clamps_length(client):
    res = client.post("/api/generate", json={"model": "wan-2-2", "prompt": "waves", "seconds": 99, "aspect": "9:16"})
    job = res.get_json()["jobs"][0]
    assert job["seconds"] == MODELS["wan-2-2"].max_seconds
    assert (job["width"], job["height"]) == (704, 1280)
    done = wait(client, job["id"])
    assert done["status"] == "done", done
    assert client.get(f"/media/{done['file']}").data[:4] == b"RIFF"


def test_many_generations_are_never_metered(client):
    for _ in range(30):
        assert client.post("/api/generate", json={"model": "flux2-klein-4b", "prompt": "x"}).status_code == 202


@pytest.mark.parametrize("body", [
    {"model": "nope", "prompt": "x"},
    {"model": "ltx-2", "prompt": "  "},
    {"model": "ltx-2", "prompt": "x", "aspect": "4:3"},
    {"model": "ltx-2", "prompt": "x", "seed": "abc"},
    {"model": "ltx-2", "prompt": "x" * 2001},
])
def test_bad_requests_are_rejected(client, body):
    assert client.post("/api/generate", json=body).status_code == 400


def test_delete_removes_take_and_file(client, tmp_path):
    job = client.post("/api/generate", json={"model": "z-image-turbo", "prompt": "x"}).get_json()["jobs"][0]
    done = wait(client, job["id"])
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 200
    assert client.get(f"/api/jobs/{job['id']}").status_code == 404
    assert not (tmp_path / done["file"]).exists()


def test_library_survives_restart(tmp_path):
    first = create_app(out_dir=str(tmp_path), engine=PreviewEngine()).test_client()
    job = first.post("/api/generate", json={"model": "z-image-turbo", "prompt": "x"}).get_json()["jobs"][0]
    wait(first, job["id"])
    second = create_app(out_dir=str(tmp_path), engine=PreviewEngine()).test_client()
    assert [j["id"] for j in second.get("/api/jobs").get_json()["jobs"]] == [job["id"]]


def test_frame_counts_fit_model_constraints():
    assert MODELS["wan-2-2"].frames_for(5) == 121      # 4k + 1
    assert MODELS["ltx-2"].frames_for(5) == 121        # 8k + 1
    assert (MODELS["ltx-2"].frames_for(3) - 1) % 8 == 0


def png_bytes(size=(900, 500)):
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, (200, 40, 40)).save(buf, "PNG")
    buf.seek(0)
    return buf


def test_upload_then_animate_from_start_frame(client):
    up = client.post("/api/upload", data={"image": (png_bytes(), "frame.png")}, content_type="multipart/form-data")
    assert up.status_code == 201
    frame = up.get_json()
    assert frame["media"] == "image" and frame["uploaded"] and frame["prompt"] == "frame.png"
    for model in ("wan-2-2", "ltx-2", "ltx-video"):
        job = client.post("/api/generate", json={"model": model, "prompt": "push in", "start_take": frame["id"]}).get_json()["jobs"][0]
        assert job["start_take"] == frame["id"]
        done = wait(client, job["id"])
        assert done["status"] == "done", done


def test_generated_image_can_be_a_start_frame(client):
    still = client.post("/api/generate", json={"model": "z-image-turbo", "prompt": "a harbour"}).get_json()["jobs"][0]
    wait(client, still["id"])
    res = client.post("/api/generate", json={"model": "wan-2-2", "prompt": "boats drift", "start_take": still["id"]})
    assert wait(client, res.get_json()["jobs"][0]["id"])["status"] == "done"


def test_start_frame_rules(client):
    frame = client.post("/api/upload", data={"image": (png_bytes(), "f.png")}, content_type="multipart/form-data").get_json()
    # image models cannot start from a frame; unknown or non-image takes are refused
    assert client.post("/api/generate", json={"model": "z-image-turbo", "prompt": "x", "start_take": frame["id"]}).status_code == 400
    assert client.post("/api/generate", json={"model": "wan-2-2", "prompt": "x", "start_take": "missing"}).status_code == 400
    clip = client.post("/api/generate", json={"model": "wan-2-2", "prompt": "x"}).get_json()["jobs"][0]
    wait(client, clip["id"])
    assert client.post("/api/generate", json={"model": "wan-2-2", "prompt": "x", "start_take": clip["id"]}).status_code == 400


def test_upload_rejects_non_images(client):
    import io

    bad = client.post("/api/upload", data={"image": (io.BytesIO(b"<script>alert(1)</script>"), "x.png")}, content_type="multipart/form-data")
    assert bad.status_code == 400
    assert client.post("/api/upload", data={}, content_type="multipart/form-data").status_code == 400
    assert client.get("/api/jobs").get_json()["jobs"] == []


def test_config_marks_which_models_take_a_start_frame(client):
    models = {m["id"]: m["supports_start_image"] for m in client.get("/api/config").get_json()["models"]}
    assert models == {"z-image-turbo": False, "qwen-image-2512": False, "flux2-klein-4b": False, "wan-2-2": True, "ltx-2": True, "ltx-video": True, "ace-step": False, "kokoro": False}


def test_ltx_video_uses_its_own_sizes_and_frame_rule(client):
    spec = MODELS["ltx-video"]
    assert (spec.pipeline, spec.i2v_pipeline) == ("LTXPipeline", "LTXImageToVideoPipeline")
    for aspect, size in {"16:9": (1024, 576), "1:1": (704, 704), "9:16": (576, 1024)}.items():
        job = client.post("/api/generate", json={"model": "ltx-video", "prompt": "x", "aspect": aspect}).get_json()["jobs"][0]
        assert (job["width"], job["height"]) == size and size[0] % 32 == 0 and size[1] % 32 == 0
    frames = spec.frames_for(10)
    assert (frames - 1) % 8 == 0 and frames <= 257


def test_every_pipeline_class_exists_in_diffusers_source():
    """Guards against typos in class names without needing torch installed."""
    import importlib.util

    found = importlib.util.find_spec("diffusers")
    if found is None:
        pytest.skip("diffusers is not installed")
    init = open(found.origin).read()
    for spec in MODELS.values():
        for name in filter(None, (spec.pipeline, spec.i2v_pipeline)):
            assert f'"{name}"' in init, name


def wav_info(data):
    import io
    import wave

    with wave.open(io.BytesIO(data)) as f:
        return f.getnframes() / f.getframerate(), f.getnchannels()


def test_music_take(client):
    res = client.post("/api/generate", json={"model": "ace-step", "prompt": "roots reggae", "seconds": 999, "lyrics": " la la ", "seed": 3})
    job = res.get_json()["jobs"][0]
    assert job["seconds"] == 120 and job["lyrics"] == "la la" and job["width"] is None
    short = client.post("/api/generate", json={"model": "ace-step", "prompt": "roots reggae", "seconds": 6}).get_json()["jobs"][0]
    done = wait(client, short["id"])
    assert done["status"] == "done" and done["media"] == "audio" and done["placeholder"] is True
    seconds, _ = wav_info(client.get(f"/media/{done['file']}").data)
    assert abs(seconds - 6) < 0.1


def test_voiceover_take(client):
    script = "Once upon a time. " * 200                     # longer than the 2000-character scene limit
    job = client.post("/api/generate", json={"model": "kokoro", "prompt": script, "voice": "bm_george", "speed": 9}).get_json()["jobs"][0]
    assert job["voice"] == "bm_george" and job["speed"] == 2.0
    done = wait(client, job["id"])
    assert done["status"] == "done" and done["media"] == "audio"
    assert wav_info(client.get(f"/media/{done['file']}").data)[0] > 1
    assert client.post("/api/generate", json={"model": "kokoro", "prompt": "hi", "voice": "nobody"}).status_code == 400
    assert client.post("/api/generate", json={"model": "kokoro", "prompt": "x" * 5001}).status_code == 400


def make(client, **body):
    return wait(client, client.post("/api/generate", json=body).get_json()["jobs"][0]["id"])


@pytest.fixture
def ffmpeg():
    import movie

    path = movie.ffmpeg_path()
    if not path:
        pytest.skip("ffmpeg is not installed")
    return path


def test_movie_cut_joins_takes_and_mixes_sound(client, tmp_path, ffmpeg):
    import movie

    still = make(client, model="z-image-turbo", prompt="a harbour")
    clip = make(client, model="wan-2-2", prompt="boats drift")
    voice = make(client, model="kokoro", prompt="The tide was rising. Nobody on the quay had noticed yet.")
    music = make(client, model="ace-step", prompt="slow dub", seconds=5)
    res = client.post("/api/movie", json={
        "clips": [still["id"], clip["id"], still["id"]], "voice": voice["id"], "music": music["id"],
        "still_seconds": 2, "music_volume": 0.3, "title": "Harbour",
    })
    assert res.status_code == 202
    done = wait(client, res.get_json()["id"], timeout=120)
    assert done["status"] == "done", done
    assert done["kind"] == "movie" and done["media"] == "video" and done["prompt"] == "Harbour"
    assert done["placeholder"] is True                       # built from placeholder takes
    seconds, has_audio = movie.probe(ffmpeg, str(tmp_path / done["file"]))
    assert has_audio and abs(seconds - 6) < 0.5              # 2 s still + 2 s clip + 2 s still
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".cut-")]   # work folder cleaned up


def test_silent_movie_and_long_voiceover_note(client, tmp_path, ffmpeg):
    import movie

    still = make(client, model="z-image-turbo", prompt="x")
    silent = wait(client, client.post("/api/movie", json={"clips": [still["id"]], "still_seconds": 1}).get_json()["id"], timeout=60)
    assert silent["status"] == "done" and "note" not in silent
    assert abs(movie.probe(ffmpeg, str(tmp_path / silent["file"]))[0] - 1) < 0.3
    voice = make(client, model="kokoro", prompt="word " * 40)
    cut = wait(client, client.post("/api/movie", json={"clips": [still["id"]], "voice": voice["id"], "still_seconds": 1}).get_json()["id"], timeout=60)
    assert cut["status"] == "done" and "longer than the picture" in cut["note"]


def test_movie_rules(client, ffmpeg):
    still = make(client, model="z-image-turbo", prompt="x")
    music = make(client, model="ace-step", prompt="x", seconds=5)
    post = lambda **body: client.post("/api/movie", json=body).status_code
    assert post(clips=[]) == 400
    assert post(clips=["missing"]) == 400
    assert post(clips=[music["id"]]) == 400                               # sound is not a picture
    assert post(clips=[still["id"]], voice=still["id"]) == 400            # a picture is not a voiceover
    assert post(clips=[still["id"]], music_volume="loud") == 400
    assert post(clips=[still["id"]] * 61) == 400


def test_stereo_wav_writer(tmp_path):
    import numpy as np

    import audio

    path = str(tmp_path / "t.wav")
    audio.write_tensor(path, np.stack([np.ones(4800), -np.ones(4800)]) * 2, 48000)   # out of range on purpose
    data = open(path, "rb").read()
    assert wav_info(data) == (0.1, 2)
    assert np.frombuffer(data[-4:], dtype="<i2").tolist() == [32767, -32767]         # clipped and interleaved


def start_battle(client, **body):
    res = client.post("/api/battle", json={"kind": "video", "prompt": "waves", **body})
    assert res.status_code == 202, res.get_json()
    data = res.get_json()
    for job in data["jobs"]:
        wait(client, job["id"])
    return data["battle"]


def test_battle_is_blind_until_voted(client):
    res = client.post("/api/battle", json={"kind": "video", "prompt": "waves", "seconds": 9, "seed": 5})
    data = res.get_json()
    a, b = data["jobs"]
    assert a["masked"] and a["model"] is None and "models" not in data["battle"]
    # Same seed and the same length: 9 s asked, capped by the shorter of the two models' limits (5 s or 10 s).
    assert a["seed"] == b["seed"] == 5 and a["seconds"] == b["seconds"] and a["seconds"] in (5.0, 9.0)
    assert client.post(f"/api/battles/{data['battle']['id']}/vote", json={"winner": "a"}).status_code in (200, 409)

    battle = start_battle(client)
    listed = {j["id"]: j for j in client.get("/api/jobs").get_json()["jobs"]}
    assert listed[battle["a"]]["model_name"] == "Hidden until you vote"
    assert client.get(f"/api/jobs/{battle['a']}").get_json()["model"] is None
    assert client.post(f"/api/battles/{battle['id']}/vote", json={"winner": "maybe"}).status_code == 400
    voted = client.post(f"/api/battles/{battle['id']}/vote", json={"winner": "b"}).get_json()
    names = {m.name for m in MODELS.values() if m.kind == "video"}
    assert voted["winner"] == "b" and voted["models"]["a"] != voted["models"]["b"]
    assert set(voted["models"].values()) <= names
    assert client.get(f"/api/jobs/{battle['a']}").get_json()["model_name"] == voted["models"]["a"]
    assert client.post(f"/api/battles/{battle['id']}/vote", json={"winner": "a"}).status_code == 409   # one vote only


def test_placeholder_battles_do_not_reach_the_leaderboard(client):
    battle = start_battle(client, kind="image")
    voted = client.post(f"/api/battles/{battle['id']}/vote", json={"winner": "tie"}).get_json()
    assert voted["counts"] is False
    assert client.get("/api/arena").get_json()["leaderboard"] == {}


def test_battle_rules_and_cleanup(client, tmp_path):
    post = lambda **body: client.post("/api/battle", json=body).status_code
    assert post(kind="music", prompt="x") == 400
    assert post(kind="video", prompt="") == 400
    assert post(kind="video", prompt="x", aspect="4:3") == 400
    assert post(kind="image", prompt="x", start_take="nope") == 400      # image models cannot start from a frame
    battle = start_battle(client)
    assert client.delete(f"/api/jobs/{battle['a']}").status_code == 200  # one side gone: the battle goes too
    assert client.get("/api/arena").get_json()["battles"] == []
    assert client.get(f"/api/jobs/{battle['b']}").get_json().get("masked") is None
    other = start_battle(client)
    assert client.delete(f"/api/battles/{other['id']}").status_code == 200
    assert client.get(f"/api/jobs/{other['a']}").get_json()["model"] is not None   # takes kept, names revealed
    kept = start_battle(client)
    client.post(f"/api/battles/{kept['id']}/vote", json={"winner": "a"})
    assert client.delete(f"/api/battles/{kept['id']}").status_code == 409
    again = create_app(out_dir=str(tmp_path), engine=PreviewEngine()).test_client()
    assert [b["id"] for b in again.get("/api/arena").get_json()["battles"]] == [kept["id"]]


class RecordingEngine(PreviewEngine):
    """Keeps the prompt each take was rendered with, so a test can see what the model was given."""

    def __init__(self):
        super().__init__()
        self.prompts = []

    def generate(self, spec, req, out_dir, stem, progress):
        self.prompts.append(req["prompt"])
        return super().generate(spec, req, out_dir, stem, progress)


def test_context_box_is_added_after_the_scene(tmp_path):
    engine = RecordingEngine()
    client = create_app(out_dir=str(tmp_path), engine=engine).test_client()
    body = {"model": "z-image-turbo", "prompt": "a red kite", "context": "  1950s harbour town, overcast  "}
    job = client.post("/api/generate", json=body).get_json()["jobs"][0]
    assert job["prompt"] == "a red kite"                      # the scene stays as written
    assert job["context"] == "1950s harbour town, overcast"   # trimmed, and kept for Reuse
    wait(client, job["id"])
    assert engine.prompts == ["a red kite\n\n1950s harbour town, overcast"]


def test_context_is_optional_and_voiceovers_take_none(client):
    job = client.post("/api/generate", json={"model": "z-image-turbo", "prompt": "a kite"}).get_json()["jobs"][0]
    assert job["context"] == ""
    voice = client.post("/api/generate", json={"model": "kokoro", "prompt": "Hello there", "context": "whisper"})
    assert voice.get_json()["jobs"][0]["context"] == ""       # the voice speaks the scene only


def test_context_limit(client):
    post = lambda **body: client.post("/api/generate", json={"model": "z-image-turbo", "prompt": "x", **body})
    assert post(context="c" * 1001).status_code == 400
    assert post(context="c" * 1000).status_code == 202
    assert client.post("/api/battle", json={"kind": "image", "prompt": "x", "context": "c" * 1001}).status_code == 400


def test_battle_takes_share_the_context(tmp_path):
    engine = RecordingEngine()
    client = create_app(out_dir=str(tmp_path), engine=engine).test_client()
    data = client.post("/api/battle", json={"kind": "image", "prompt": "waves", "context": "stormy sea"}).get_json()
    a, b = data["jobs"]
    assert a["context"] == b["context"] == data["battle"]["context"] == "stormy sea"
    for job in data["jobs"]:
        wait(client, job["id"])
    assert engine.prompts == ["waves\n\nstormy sea", "waves\n\nstormy sea"]


def test_take_keeps_the_settings_it_was_made_with(client):
    body = {"model": "z-image-turbo", "scene": "a kite", "look": "black-and-white film noir",
            "directions": ["slow dolly in"], "aspect": "9:16", "prompt": "a kite, black-and-white film noir, slow dolly in"}
    job = client.post("/api/generate", json=body).get_json()["jobs"][0]
    assert job["scene"] == "a kite" and job["look"] == "black-and-white film noir"
    assert job["directions"] == ["slow dolly in"] and job["aspect"] == "9:16"


def test_continue_from_a_video_take(client, ffmpeg):
    job = client.post("/api/generate", json={"model": "wan-2-2", "prompt": "waves", "seconds": 2}).get_json()["jobs"][0]
    done = wait(client, job["id"])
    assert done["status"] == "done", done
    res = client.post(f"/api/jobs/{job['id']}/last-frame", json={})
    assert res.status_code == 201, res.get_json()
    picture = res.get_json()
    assert picture["media"] == "image" and picture["continued_from"] == job["id"]
    assert picture["placeholder"] == bool(done.get("placeholder"))      # a picture from a placeholder stays flagged
    assert client.get(f"/media/{picture['file']}").data[:4] == b"\x89PNG"
    assert client.post(f"/api/jobs/{picture['id']}/last-frame", json={}).status_code == 400   # a picture has no motion


def test_last_frame_from_an_mp4_take(tmp_path, ffmpeg):
    import json
    import subprocess

    clip = os.path.join(tmp_path, "clip.mp4")
    subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x48:d=1",
                    "-pix_fmt", "yuv420p", clip], check=True)
    take = {"id": "clip1", "model": "wan-2-2", "model_name": "Wan 2.2", "kind": "video", "prompt": "red",
            "status": "done", "progress": 1.0, "created": time.time(), "file": "clip.mp4", "media": "video",
            "width": 64, "height": 48, "placeholder": False}
    with open(os.path.join(tmp_path, "library.json"), "w") as f:
        json.dump([take], f)
    client = create_app(out_dir=str(tmp_path), engine=PreviewEngine()).test_client()
    res = client.post("/api/jobs/clip1/last-frame", json={})
    assert res.status_code == 201, res.get_json()
    assert client.get(f"/media/{res.get_json()['file']}").data[:4] == b"\x89PNG"


def test_deleted_take_comes_back_with_undo(client):
    job = client.post("/api/generate", json={"model": "z-image-turbo", "prompt": "a kite"}).get_json()["jobs"][0]
    done = wait(client, job["id"])
    assert client.delete(f"/api/jobs/{job['id']}").get_json()["undo"] is True
    assert client.get(f"/api/jobs/{job['id']}").status_code == 404
    assert client.get(f"/media/{done['file']}").status_code == 404      # the trash is not served to the browser
    back = client.post(f"/api/jobs/{job['id']}/restore")
    assert back.status_code == 200 and back.get_json()["id"] == job["id"]
    assert client.get(f"/media/{done['file']}").data[:4] == b"\x89PNG"
    assert client.post(f"/api/jobs/{job['id']}/restore").status_code == 404   # one undo only


def test_undo_expires_and_the_file_is_removed(client, tmp_path, monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module, "TRASH_SECONDS", 0)
    job = client.post("/api/generate", json={"model": "z-image-turbo", "prompt": "a kite"}).get_json()["jobs"][0]
    wait(client, job["id"])
    client.delete(f"/api/jobs/{job['id']}")
    time.sleep(0.05)
    assert client.post(f"/api/jobs/{job['id']}/restore").status_code == 404
    assert os.listdir(os.path.join(tmp_path, ".trash")) == []


def test_movie_cards_and_clip_timing(client, ffmpeg):
    still = client.post("/api/generate", json={"model": "z-image-turbo", "prompt": "a kite"}).get_json()["jobs"][0]
    wait(client, still["id"])
    body = {"clips": [{"id": still["id"], "hold": 2}], "title": "Harbour", "title_card": True, "credits": "Made at home"}
    film = wait(client, client.post("/api/movie", json=body).get_json()["id"], timeout=90)
    assert film["status"] == "done", film
    assert abs(film["seconds"] - 8) < 0.4          # 3 s title card + 2 s still + 3 s credits
    trimmed = client.post("/api/movie", json={"clips": [{"id": film["id"], "start": 1, "length": 2}]}).get_json()
    short = wait(client, trimmed["id"], timeout=90)
    assert short["status"] == "done" and abs(short["seconds"] - 2) < 0.4
    assert client.post("/api/movie", json={"clips": [{"id": still["id"], "hold": "long"}]}).status_code == 400


def test_master_a_sound_take(client, ffmpeg):
    track = client.post("/api/generate", json={"model": "ace-step", "prompt": "roots reggae", "seconds": 15}).get_json()["jobs"][0]
    wait(client, track["id"])
    res = client.post(f"/api/jobs/{track['id']}/master", json={"preset": "music"})
    assert res.status_code == 201, res.get_json()
    mastered = res.get_json()
    assert mastered["kind"] == "music" and mastered["mastered_from"] == track["id"] and mastered["placeholder"] is True
    assert abs(mastered["lufs"] - (-14.0)) <= 1.5 and mastered["true_peak"] <= 0.0   # at the streaming target
    assert client.get(f"/media/{mastered['file']}").data[:4] == b"RIFF"
    voice = client.post("/api/generate", json={"model": "kokoro", "prompt": "The light stays on tonight."}).get_json()["jobs"][0]
    wait(client, voice["id"])
    vocal = client.post(f"/api/jobs/{voice['id']}/master", json={"preset": "vocal"})
    assert vocal.status_code == 201 and vocal.get_json()["model_name"] == "Mastered · Vocal chain"
    assert client.post(f"/api/jobs/{track['id']}/master", json={"preset": "loud"}).status_code == 400
    picture = client.post("/api/generate", json={"model": "z-image-turbo", "prompt": "x"}).get_json()["jobs"][0]
    wait(client, picture["id"])
    assert client.post(f"/api/jobs/{picture['id']}/master", json={"preset": "music"}).status_code == 400


def test_cut_to_the_beat(tmp_path, ffmpeg):
    import json
    import math
    import struct
    import wave

    import movie

    # A 20-second click track at exactly 120 beats per minute.
    rate, track = 22050, os.path.join(tmp_path, "click.wav")
    with wave.open(track, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        frames = bytearray()
        for n in range(rate * 20):
            since_beat = (n % (rate // 2)) / rate
            frames += struct.pack("<h", int(20000 * math.exp(-since_beat * 40) * math.sin(2 * math.pi * 880 * since_beat)))
        w.writeframes(bytes(frames))
    assert abs(movie.tempo(ffmpeg, track) - 120) < 2
    import random

    hiss = os.path.join(tmp_path, "hiss.wav")       # steady noise has no beat to find
    with wave.open(hiss, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        noise = random.Random(1)
        w.writeframes(b"".join(struct.pack("<h", noise.randint(-8000, 8000)) for _ in range(rate * 10)))
    assert movie.tempo(ffmpeg, hiss) is None
    take = {"id": "click", "model": "ace-step", "model_name": "ACE-Step 1.5", "kind": "music", "prompt": "click",
            "status": "done", "progress": 1.0, "created": time.time(), "file": "click.wav", "media": "audio"}
    with open(os.path.join(tmp_path, "library.json"), "w") as f:
        json.dump([take], f)
    client = create_app(out_dir=str(tmp_path), engine=PreviewEngine()).test_client()
    still = client.post("/api/generate", json={"model": "z-image-turbo", "prompt": "a kite"}).get_json()["jobs"][0]
    wait(client, still["id"])
    body = {"clips": [{"id": still["id"], "hold": 2.2}, {"id": still["id"], "hold": 1.3}], "music": "click", "beat_sync": True}
    film = wait(client, client.post("/api/movie", json=body).get_json()["id"], timeout=90)
    assert film["status"] == "done", film
    assert abs(film["bpm"] - 120) < 2
    assert abs(film["seconds"] - 3.5) < 0.3      # 2.2 s snaps to 4 beats (2 s), 1.3 s to 3 beats (1.5 s)
    silent = client.post("/api/movie", json={"clips": [still["id"]], "beat_sync": True}).get_json()
    assert silent["beat_sync"] is False           # no soundtrack, so there is no beat to cut to


def test_beat_maker(client, ffmpeg):
    import movie

    styles = {b["id"]: b for b in client.get("/api/config").get_json()["beat_styles"]}
    assert set(styles) == {"boom-bap", "trap", "one-drop", "dancehall", "house", "smooth-melodic",
                           "dark-trap", "drill", "g-funk", "bounce", "afrobeats", "lo-fi"}
    for style in styles:                                       # every style renders, at its own tempo
        made = client.post("/api/beat", json={"style": style, "bars": 2, "seed": 4})
        assert made.status_code == 201 and made.get_json()["beat_bpm"] == styles[style]["bpm"], style
    smooth = client.post("/api/beat", json={"style": "smooth-melodic", "bars": 4, "seed": 9})
    assert smooth.status_code == 201 and smooth.get_json()["beat_bpm"] == 84 and smooth.get_json()["model_name"] == "Beat maker · Smooth melodic"
    res = client.post("/api/beat", json={"style": "house", "bpm": 124, "bars": 8, "seed": 3})
    assert res.status_code == 201, res.get_json()
    beat = res.get_json()
    assert beat["kind"] == "music" and beat["media"] == "audio" and not beat.get("placeholder")   # real output of the tool
    assert abs(beat["seconds"] - 8 * 4 * 60 / 124) < 0.1
    listed = client.get(f"/api/jobs/{beat['id']}").get_json()
    assert client.get(f"/media/{listed['file']}").data[:4] == b"RIFF"
    path = os.path.join(client.application.config["YARDI_OUT"], listed["file"])
    assert abs(movie.tempo(ffmpeg, path) - 124) < 3          # the tempo it was asked for is the tempo it plays at
    again = client.post("/api/beat", json={"style": "house", "bpm": 124, "bars": 8, "seed": 3}).get_json()
    same = lambda j: client.get(f"/media/{j['file']}").data
    assert same(beat) == same(again)                          # the same seed gives the same beat
    # A swung beat defeats tempo detection, so the cut uses the tempo the beat was made at.
    drop = client.post("/api/beat", json={"style": "one-drop", "bpm": 75, "bars": 4}).get_json()
    still = client.post("/api/generate", json={"model": "z-image-turbo", "prompt": "a kite"}).get_json()["jobs"][0]
    wait(client, still["id"])
    body = {"clips": [{"id": still["id"], "hold": 3}], "music": drop["id"], "beat_sync": True}
    film = wait(client, client.post("/api/movie", json=body).get_json()["id"], timeout=90)
    assert film["status"] == "done" and film["bpm"] == 75
    assert abs(film["seconds"] - 3.2) < 0.3                   # 3 s snaps to 4 beats at 75 BPM, which is 3.2 s
    # A pattern drawn on the grid replaces the style's own, and can use the clap and the open hat.
    rows = dict(styles["house"]["rows"], clap="....x.......x...", open="..x...x...x...x.", kick="x.......x.......")
    drawn = client.post("/api/beat", json={"style": "house", "bars": 2, "seed": 3, "pattern": rows})
    assert drawn.status_code == 201 and drawn.get_json()["pattern"]["clap"] == "....x.......x..."
    plain = client.post("/api/beat", json={"style": "house", "bars": 2, "seed": 3}).get_json()
    assert same(drawn.get_json()) != same(plain)              # it is audibly a different beat
    assert client.post("/api/beat", json={"style": "house", "pattern": {"kick": "xx"}}).status_code == 400
    assert client.post("/api/beat", json={"style": "house", "pattern": dict(rows, hat="o" * 16)}).status_code == 400
    assert client.post("/api/beat", json={"style": "polka"}).status_code == 400
    assert client.post("/api/beat", json={"style": "trap", "bpm": "fast"}).status_code == 400


def test_elo_leaderboard():
    import arena

    def battle(a, b, winner, t, counts=True, kind="video"):
        return {"kind": kind, "a_model": a, "b_model": b, "winner": winner, "voted_at": t, "counts": counts}

    names = {"x": "X", "y": "Y", "z": "Z"}
    board = arena.leaderboard([
        battle("x", "y", "a", 1), battle("y", "x", "b", 2), battle("x", "z", "tie", 3),
        battle("y", "x", "a", 4, counts=False),          # placeholder round: ignored
        battle("y", "z", None, 5),                       # unvoted: ignored
    ], names)
    rows = board["video"]
    assert [r["name"] for r in rows] == ["X", "Z", "Y"]
    x = rows[0]
    assert (x["wins"], x["losses"], x["ties"]) == (2, 0, 1) and x["rating"] > 1000 > rows[2]["rating"]
    assert sum(r["rating"] for r in rows) in range(2998, 3003)       # Elo is zero-sum, up to rounding
    assert arena.leaderboard([battle("x", "y", "a", 1)], names)["video"][0]["rating"] == 1016
