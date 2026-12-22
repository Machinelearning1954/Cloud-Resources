import io
import os
import re
import subprocess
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


# ---------- Your own song and footage ----------

SINE = ["-f", "lavfi", "-i", "sine=f=440:d=2"]                           # ffmpeg's test tone peaks at 1/8 of full scale
SMALL = ["-f", "lavfi", "-i", "color=c=0x2060C0:s=320x240:r=30:d=2"]
H264 = ["-c:v", "libx264", "-pix_fmt", "yuv420p"]


@pytest.fixture
def src(tmp_path_factory):
    """A folder for the files a test uploads, kept apart from the studio's output folder."""
    return tmp_path_factory.mktemp("src")


def tone_wav(seconds=3.0, rate=22050, freq=440.0, level=0.5, right=None):
    """A WAV of one steady tone, written with the wave module. Mono, or stereo with `right` Hz on the right side."""
    import math
    import struct
    import wave

    sides = [freq] if right is None else [freq, right]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(len(sides)); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(32767 * level * math.sin(2 * math.pi * hz * n / rate)))
                               for n in range(int(seconds * rate)) for hz in sides))
    buf.seek(0)
    return buf


def pcm_sides(data):
    """The left and right samples of a 16-bit stereo WAV held in memory."""
    import wave
    from array import array

    with wave.open(io.BytesIO(data)) as w:
        assert (w.getnchannels(), w.getsampwidth()) == (2, 2)
        pcm = array("h")
        pcm.frombytes(w.readframes(w.getnframes()))
    return pcm[0::2], pcm[1::2]


def rising(samples):
    """How many times a signal crosses zero going up: the number of cycles of a steady tone."""
    return sum(1 for a, b in zip(samples, samples[1:]) if a < 0 <= b)


def made_by_ffmpeg(ffmpeg, path, *args):
    """A test file written by ffmpeg. Skips the test when this ffmpeg build cannot write that kind."""
    if subprocess.run([ffmpeg, "-v", "error", "-y", *args, str(path)], capture_output=True).returncode != 0:
        pytest.skip(f"this ffmpeg cannot write {os.path.basename(str(path))}")
    return str(path)


def send(client, field, source, name, **form):
    """Upload one file. `source` is a path or an open stream; `name` is what the browser would call it."""
    stream = open(source, "rb") if isinstance(source, str) else source
    with stream:
        return client.post("/api/upload", data={field: (stream, name), **form}, content_type="multipart/form-data")


def frame_colour(ffmpeg, path, at=0.0):
    """The average (r, g, b) of the frame `at` seconds into a video, read back with ffmpeg."""
    raw = subprocess.run([ffmpeg, "-v", "error", "-ss", str(at), "-i", str(path), "-frames:v", "1", "-vf", "scale=1:1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return tuple(raw[:3])


def sound_level(ffmpeg, path):
    """The RMS level of a file's sound, from 0 to 1, read back with ffmpeg."""
    from array import array

    raw = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    samples = array("h")
    samples.frombytes(raw[: len(raw) // 2 * 2])
    return (sum(v * v for v in samples) / max(1, len(samples))) ** 0.5 / 32768


def test_upload_a_song_becomes_a_music_take(client, tmp_path, ffmpeg):
    import wave

    res = send(client, "audio", tone_wav(seconds=3.0), "Harbour Song.wav")
    assert res.status_code == 201, res.get_json()
    take = res.get_json()
    assert (take["kind"], take["media"], take["model"], take["model_name"]) == ("music", "audio", "upload", "Your upload")
    assert take["status"] == "done" and take["uploaded"] is True and take["prompt"] == "Harbour Song.wav"
    assert not take.get("placeholder")                          # a real recording, not a stand-in
    assert take["file"] == take["id"] + ".wav"                  # the name on disk is the server's, never the client's
    assert abs(take["seconds"] - 3.0) < 0.05
    # The studio's own copy, read back: 48 kHz stereo, the same length, the same tone at the same level.
    data = client.get(f"/media/{take['file']}").data
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (48000, 2, 2)
        assert abs(w.getnframes() / 48000 - 3.0) < 0.02
    left, right = pcm_sides(data)
    assert left == right                                        # a mono file plays on both sides,
    assert abs(max(left) / 32767 - 0.5) < 0.02                  # at the level it came in at,
    assert abs(rising(left) - 440 * 3) <= 3                     # and is still 440 Hz
    assert {p.name for p in tmp_path.iterdir()} == {"library.json", take["file"]}   # no file as sent, no work folder
    again = create_app(out_dir=str(tmp_path), engine=PreviewEngine()).test_client()
    assert [j["id"] for j in again.get("/api/jobs").get_json()["jobs"]] == [take["id"]]
    # A stereo song keeps its two sides apart: 440 Hz on the left, 660 Hz on the right.
    wide = send(client, "audio", tone_wav(seconds=2.0, right=660.0), "wide.wav").get_json()
    left, right = pcm_sides(client.get(f"/media/{wide['file']}").data)
    assert abs(rising(left) - 440 * 2) <= 3 and abs(rising(right) - 660 * 2) <= 3
    assert abs(max(left) / 32767 - 0.5) < 0.02 and abs(max(right) / 32767 - 0.5) < 0.02
    # The folder a file waits in while it is copied is never served, even if one were left behind.
    (tmp_path / ".up-left").mkdir()
    (tmp_path / ".up-left" / "sent").write_bytes(b"a file as sent")
    assert client.get("/media/.up-left/sent").status_code == 404


@pytest.mark.parametrize("name, args, field, kind", [
    ("a.mp3", [*SINE, "-c:a", "libmp3lame"], "audio", "music"),
    ("a.flac", [*SINE, "-c:a", "flac"], "audio", "music"),
    ("a.ogg", [*SINE, "-c:a", "libvorbis"], "audio", "music"),
    ("a.m4a", [*SINE, "-c:a", "aac"], "audio", "music"),
    ("v.mp4", [*SMALL, *SINE, *H264, "-c:a", "aac", "-shortest"], "video", "video"),
    ("v.mov", [*SMALL, *SINE, *H264, "-c:a", "aac", "-shortest"], "video", "video"),
    ("v.mkv", [*SMALL, *SINE, *H264, "-c:a", "flac", "-shortest"], "video", "video"),
    ("v.webm", [*SMALL, *SINE, "-c:v", "libvpx", "-c:a", "libvorbis", "-shortest"], "video", "video"),
    ("sound-only.mp4", [*SINE, "-c:a", "aac"], "video", "music"),        # sent as video, but there is no picture in it
    ("film.mp4", [*SMALL, *SINE, *H264, "-c:a", "aac", "-shortest"], "audio", "music"),   # sent as audio: only the sound is kept
])
def test_upload_reads_each_listed_format_by_its_contents(client, src, ffmpeg, name, args, field, kind):
    source = made_by_ffmpeg(ffmpeg, src / name, *args)
    res = send(client, field, source, "untitled")               # the name gives nothing away, so the contents decide
    assert res.status_code == 201, res.get_json()
    take = res.get_json()
    assert take["kind"] == kind and abs(take["seconds"] - 2.0) < 0.25
    data = client.get(f"/media/{take['file']}").data
    if kind == "music":
        assert take["file"].endswith(".wav") and wav_info(data)[1] == 2 and abs(wav_info(data)[0] - 2.0) < 0.25
    else:
        assert take["file"].endswith(".mp4") and data[4:8] == b"ftyp" and (take["width"], take["height"]) == (320, 240)


def test_upload_footage_becomes_a_video_take(client, tmp_path, src, ffmpeg):
    import movie

    clip = made_by_ffmpeg(ffmpeg, src / "shot.mp4", "-f", "lavfi", "-i", "color=c=0x2060C0:s=1920x1080:r=30:d=2",
                          *SINE, *H264, "-c:a", "aac", "-shortest",
                          "-metadata", "title=Shot on the quay", "-metadata", "location=+17.9712-076.7936/")
    sent = subprocess.run([ffmpeg, "-hide_banner", "-i", clip], capture_output=True, text=True).stderr
    assert "Shot on the quay" in sent and "17.9712" in sent      # the file as sent says what it is and where it was shot
    res = send(client, "video", clip, "shot.mp4")
    assert res.status_code == 201, res.get_json()
    take = res.get_json()
    assert (take["kind"], take["media"], take["model"], take["model_name"]) == ("video", "video", "upload", "Your upload")
    assert take["uploaded"] is True and not take.get("placeholder") and take["file"] == take["id"] + ".mp4"
    assert (take["width"], take["height"]) == movie.frame_size(1920, 1080) == (1280, 720)    # the movie cut's own cap
    assert take["aspect"] == "1280×720" and take["prompt"] == "shot.mp4" and abs(take["seconds"] - 2.0) < 0.25
    # The studio's own copy, read back with ffmpeg.
    stored = str(tmp_path / take["file"])
    told = subprocess.run([ffmpeg, "-hide_banner", "-i", stored], capture_output=True, text=True).stderr
    assert re.search(r"Video: h264 .*yuv420p.* 1280x720 .* 24 fps", told), told
    assert re.search(r"Audio: aac .*48000 Hz, stereo", told), told
    assert "Shot on the quay" not in told and "17.9712" not in told      # the studio's copy does not
    r, g, b = frame_colour(ffmpeg, stored, 1.0)
    assert abs(r - 0x20) < 24 and abs(g - 0x60) < 24 and abs(b - 0xC0) < 24      # the same picture
    assert 0.07 < sound_level(ffmpeg, stored) < 0.11             # the same sound: a 1/8-scale tone has an RMS of 0.088
    assert {p.name for p in tmp_path.iterdir()} == {"library.json", take["file"]}


@pytest.mark.parametrize("picture, shown", [
    ("color=c=red:s=1080x1920:r=30:d=1", (1080, 1920)),          # upright stays upright: 720 by 1280
    ("color=c=red:s=2000x1126:r=30:d=1", (2000, 1126)),
    ("color=c=red:s=1000x562:r=30:d=1", (1000, 562)),            # already small enough, so never enlarged
    ("color=c=red:s=720x576:r=25:d=1,setsar=16/15", (768, 576)), # stretched pixels: shown 768 wide, stored square
])
def test_uploaded_footage_gets_the_movie_frame_size(client, tmp_path, src, ffmpeg, picture, shown):
    import movie

    clip = made_by_ffmpeg(ffmpeg, src / "clip.mkv", "-f", "lavfi", "-i", picture, *H264)
    res = send(client, "video", clip, "clip.mkv")
    assert res.status_code == 201, res.get_json()
    take = res.get_json()
    assert (take["width"], take["height"]) == movie.frame_size(*shown)
    told = subprocess.run([ffmpeg, "-hide_banner", "-i", str(tmp_path / take["file"])], capture_output=True, text=True).stderr
    assert f" {take['width']}x{take['height']} [SAR 1:1 " in told
    assert movie.probe(ffmpeg, str(tmp_path / take["file"]))[1] is False      # silent footage stays silent


def test_footage_filmed_sideways_is_stored_upright(client, src, ffmpeg):
    flat = made_by_ffmpeg(ffmpeg, src / "flat.mp4", "-f", "lavfi", "-i", "color=c=red:s=1920x1080:r=30:d=1", *H264)
    # What a phone held upright writes: wide frames, and a note to turn them a quarter turn.
    turned = made_by_ffmpeg(ffmpeg, src / "phone.mp4", "-display_rotation", "90", "-i", flat, "-c", "copy")
    take = send(client, "video", turned, "phone.mp4").get_json()
    assert (take["width"], take["height"]) == (720, 1280), take


def test_upload_refuses_what_is_not_a_song_or_footage(client, tmp_path, src, ffmpeg):
    secret = src / "secret.wav"
    secret.write_bytes(tone_wav(seconds=1.0).read())
    red = ["-f", "lavfi", "-i", "color=c=red:s=64x48:r=10:d=1"]
    avi = made_by_ffmpeg(ffmpeg, src / "clip.avi", *red, "-c:v", "mpeg4")
    aiff = made_by_ffmpeg(ffmpeg, src / "tone.aiff", *SINE)
    silent = made_by_ffmpeg(ffmpeg, src / "silent.mkv", *red, *H264)
    refused = [
        ("audio", b"just some words, not a song\n", "song.mp3"),         # a text file with a song's name
        ("video", b"<script>alert(1)</script>", "clip.mp4"),
        ("video", png_bytes().read(), "frame.mp4"),                       # a picture is not footage
        ("audio", b"", "empty.wav"),
        # Lists that name another file on this machine. ffmpeg must not open what they point to.
        ("audio", f"#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:1.0,\n{secret}\n#EXT-X-ENDLIST\n".encode(), "list.m3u8"),
        ("audio", f"ffconcat version 1.0\nfile '{secret}'\nduration 1\n".encode(), "list.ffconcat"),
        # Real sound and video that ffmpeg can read, in containers that are not on the studio's list.
        ("video", open(avi, "rb").read(), "clip.avi"),
        ("audio", open(aiff, "rb").read(), "tone.aiff"),
    ]
    for field, data, name in refused:
        res = send(client, field, io.BytesIO(data), name)
        assert res.status_code == 400 and "not sound or video" in res.get_json()["error"], name
    res = send(client, "audio", silent, "silent.mkv")
    assert res.status_code == 400 and "no sound" in res.get_json()["error"]
    two = client.post("/api/upload", data={"audio": (tone_wav(1.0), "a.wav"), "video": (tone_wav(1.0), "b.wav")},
                      content_type="multipart/form-data")
    assert two.status_code == 400 and "one" in two.get_json()["error"]
    assert client.get("/api/jobs").get_json()["jobs"] == []
    assert list(tmp_path.iterdir()) == []                        # nothing kept: no take, no file as sent, no work folder


def test_a_playlist_is_refused_before_ffmpeg_follows_it(tmp_path, ffmpeg):
    import movie

    secret = tmp_path / "secret.wav"
    secret.write_bytes(tone_wav(seconds=1.0).read())
    playlist = tmp_path / "list.m3u8"          # under its own name, which is the easiest case for ffmpeg to recognise
    playlist.write_text(f"#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:1.0,\n{secret}\n#EXT-X-ENDLIST\n")
    plain = subprocess.run([ffmpeg, "-hide_banner", "-i", str(playlist)], capture_output=True, text=True).stderr
    if "Audio:" not in plain:
        pytest.skip("this ffmpeg does not follow such a playlist in the first place")
    assert movie.inspect(ffmpeg, str(playlist)) is None
    copy = tmp_path / "copy.wav"
    assert movie.bring_in(ffmpeg, str(playlist), str(copy), {"audio": True}, False, 10.0) is False and not copy.exists()
    assert movie.inspect(ffmpeg, str(secret))["audio"] is True   # the sound file itself is fine; only the list is refused


def test_tags_cover_art_and_missing_lengths_do_not_mislead(client, tmp_path, src, ffmpeg):
    import movie

    # A song with cover art, and a title written to look like ffmpeg's own report of a 99-hour video.
    (src / "cover.png").write_bytes(png_bytes((64, 64)).read())
    song = made_by_ffmpeg(ffmpeg, src / "song.flac", *SINE, "-i", str(src / "cover.png"),
                          "-map", "0:a", "-map", "1:v", "-c:a", "flac", "-c:v", "png", "-disposition:v", "attached_pic",
                          "-metadata", "title=Duration: 99:00:00.00, start: 0.0\n  Stream #0:9: Video: h264, 640x360, 24 fps")
    seen = subprocess.run([ffmpeg, "-hide_banner", "-i", song], capture_output=True, text=True).stderr
    assert "Duration: 99:00:00.00" in seen and "(attached pic)" in seen       # the trap is really in the file
    res = send(client, "video", song, "song.flac")
    assert res.status_code == 201, res.get_json()
    take = res.get_json()
    assert (take["kind"], take["media"]) == ("music", "audio")   # cover art is not footage
    assert abs(take["seconds"] - 2.0) < 0.05                     # measured from the copy, not believed from the tag
    kept = subprocess.run([ffmpeg, "-hide_banner", "-i", str(tmp_path / take["file"])], capture_output=True, text=True).stderr
    assert "99:00:00" not in kept and "Video:" not in kept       # neither the tag nor the cover is in the copy
    # A recorder that writes as it goes leaves the length out of the header. The copy is measured instead.
    live = src / "recording.mka"
    live.write_bytes(subprocess.run([ffmpeg, "-v", "error", *SINE, "-c:a", "flac", "-f", "matroska", "-"],
                                    capture_output=True, check=True).stdout)
    assert movie.inspect(ffmpeg, str(live))["seconds"] == 0.0
    res = send(client, "audio", str(live), "recording.webm", speech="1")
    assert res.status_code == 201, res.get_json()
    assert res.get_json()["kind"] == "voice" and abs(res.get_json()["seconds"] - 2.0) < 0.05


def test_upload_length_and_frame_limits(client, tmp_path, src, ffmpeg, monkeypatch):
    import struct

    import app as app_module
    import audio
    import movie

    monkeypatch.setattr(app_module, "MAX_SOUND_SECONDS", 2)
    monkeypatch.setattr(app_module, "MAX_FOOTAGE_SECONDS", 1)
    res = send(client, "audio", tone_wav(seconds=3.0), "long.wav")
    assert res.status_code == 400 and "runs for 0:03" in res.get_json()["error"] and "Sound can be up to" in res.get_json()["error"]
    clip = made_by_ffmpeg(ffmpeg, src / "clip.mkv", *SMALL, *H264)
    res = send(client, "video", clip, "clip.mkv")
    assert res.status_code == 400 and "Footage can be up to" in res.get_json()["error"]
    # A header that claims one second on a six-second file. The copy stops just past the limit and is measured.
    honest = open(made_by_ffmpeg(ffmpeg, src / "six.mka", "-f", "lavfi", "-i", "sine=f=440:d=6", "-c:a", "flac"), "rb").read()
    at = honest.index(b"\x44\x89\x88")                           # Matroska's Duration: an 8-byte float, in milliseconds
    assert abs(struct.unpack(">d", honest[at + 3:at + 11])[0] - 6000) < 50
    claim = src / "claim.mka"
    claim.write_bytes(honest[:at + 3] + struct.pack(">d", 1000.0) + honest[at + 11:])
    assert movie.inspect(ffmpeg, str(claim))["seconds"] == 1.0   # ffmpeg believes the header
    res = send(client, "audio", str(claim), "claim.mka")
    assert res.status_code == 400 and "too long" in res.get_json()["error"]
    cut = src / "cut.wav"                                        # and the copy itself never runs past what it is given
    assert movie.bring_in(ffmpeg, str(claim), str(cut), movie.inspect(ffmpeg, str(claim)), False, 1.5) is True
    assert abs(audio.wav_seconds(str(cut)) - 1.5) < 0.02
    # A frame larger than the studio will decode.
    monkeypatch.setattr(app_module, "MAX_FOOTAGE_SECONDS", 60)
    monkeypatch.setattr(app_module, "MAX_FOOTAGE_SIDE", 300)
    res = send(client, "video", clip, "clip.mkv")
    assert res.status_code == 400 and "300 pixels" in res.get_json()["error"]
    monkeypatch.setattr(app_module, "MAX_FOOTAGE_SIDE", 320)
    kept = send(client, "video", clip, "clip.mkv")
    assert kept.status_code == 201                               # at the limit is fine
    assert [j["id"] for j in client.get("/api/jobs").get_json()["jobs"]] == [kept.get_json()["id"]]
    assert {p.name for p in tmp_path.iterdir()} == {"library.json", kept.get_json()["file"]}     # the refused files left nothing


def test_upload_size_limits(client, tmp_path, ffmpeg, monkeypatch):
    import random
    import wave

    from PIL import Image

    import app as app_module

    limits = client.get("/api/config").get_json()["upload"]
    assert limits == {"picture_bytes": 25 * 1024 * 1024, "media_bytes": 500 * 1024 * 1024}
    # A song larger than the picture limit: 26 MB of 44.1 kHz stereo WAV, a little over two and a half minutes.
    big = io.BytesIO()
    with wave.open(big, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(44100)
        w.writeframes(bytes(26 * 1024 * 1024))
    assert big.tell() > limits["picture_bytes"]
    big.seek(0)
    res = send(client, "audio", io.BytesIO(big.getvalue()), "side-one.wav")
    assert res.status_code == 201, res.get_json()
    assert abs(res.get_json()["seconds"] - 26 * 1024 * 1024 / 4 / 44100) < 0.1
    # Only the upload route takes a body that large. Any other request keeps the old limit.
    padded = client.post("/api/generate", data=b'{"model": "z-image-turbo", "prompt": "' + b"x" * (26 * 1024 * 1024) + b'"}',
                         content_type="application/json")
    assert padded.status_code == 413 and "25 MB" in padded.get_json()["error"]
    # Pictures keep their own, smaller limit, and it does not apply to sound.
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 2000)
    noise = io.BytesIO()
    Image.frombytes("RGB", (64, 64), random.Random(1).randbytes(64 * 64 * 3)).save(noise, "PNG")
    assert noise.tell() > 2000
    noise.seek(0)
    res = send(client, "image", noise, "noise.png")
    assert res.status_code == 413 and "Pictures are limited" in res.get_json()["error"]
    assert send(client, "audio", tone_wav(seconds=1.0), "tone.wav").status_code == 201
    # With a smaller limit for sound, the same small file is refused by name,
    monkeypatch.setattr(app_module, "MAX_MEDIA_BYTES", 2000)
    res = send(client, "audio", tone_wav(seconds=1.0), "tone.wav")
    assert res.status_code == 413 and "Sound and video files are limited" in res.get_json()["error"]
    # and the 26 MB song is now over the limit for the whole request, so it is refused before it is read.
    res = send(client, "audio", io.BytesIO(big.getvalue()), "side-one.wav")
    assert res.status_code == 413 and "Uploads are limited to 25 MB" in res.get_json()["error"]
    assert len(client.get("/api/jobs").get_json()["jobs"]) == 2


def test_uploaded_song_and_footage_cut_into_a_movie(client, tmp_path, src, ffmpeg):
    from PIL import Image

    import movie

    # Two seconds of red, then two of blue, so a trim and a last frame can be told apart by colour.
    clip = made_by_ffmpeg(ffmpeg, src / "shot.mkv", "-f", "lavfi", "-i", "color=c=red:s=320x240:r=24:d=2",
                          "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=24:d=2",
                          "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", *H264)
    shot = send(client, "video", clip, "shot.mkv").get_json()
    song = send(client, "audio", tone_wav(seconds=6.0), "song.wav").get_json()
    talk = send(client, "audio", tone_wav(seconds=2.0, freq=220.0), "talk.wav", speech="yes").get_json()
    assert abs(shot["seconds"] - 4.0) < 0.25 and song["kind"] == "music" and talk["kind"] == "voice"

    def cut(**body):
        res = client.post("/api/movie", json=body)
        assert res.status_code == 202, res.get_json()
        film = wait(client, res.get_json()["id"], timeout=90)
        assert film["status"] == "done", film
        return film, str(tmp_path / film["file"])

    # Trimmed to one second starting 2.5 s in, with the song as the soundtrack at full volume.
    film, path = cut(clips=[{"id": shot["id"], "start": 2.5, "length": 1}], music=song["id"], music_volume=1.0)
    assert film["placeholder"] is False                          # every part of it is real media
    assert abs(movie.probe(ffmpeg, path)[0] - 1.0) < 0.2
    r, g, b = frame_colour(ffmpeg, path, 0.5)
    assert b > 150 and r < 80                                    # the trim starts inside the blue half
    assert 0.28 < sound_level(ffmpeg, path) < 0.42               # the song is what is heard: a half-scale tone has an RMS of 0.35
    plain, plain_path = cut(clips=[shot["id"]])
    assert abs(plain["seconds"] - 4.0) < 0.3 and sound_level(ffmpeg, plain_path) < 0.01      # silent footage, no soundtrack
    r, g, b = frame_colour(ffmpeg, plain_path, 0.5)
    assert r > 150 and b < 80                                    # untrimmed, it opens on the red half
    spoken, spoken_path = cut(clips=[shot["id"]], voice=talk["id"])
    assert spoken["voice_file"] == talk["file"] and 0.2 < sound_level(ffmpeg, spoken_path) < 0.3   # two seconds of it in four
    # A film that also uses a placeholder take is still flagged as one.
    still = make(client, model="z-image-turbo", prompt="a harbour")
    mixed, _ = cut(clips=[shot["id"], still["id"]], music=song["id"], still_seconds=1)
    assert mixed["placeholder"] is True
    # Continue: the last frame of the footage is from its blue half, and it is not a placeholder.
    res = client.post(f"/api/jobs/{shot['id']}/last-frame", json={})
    assert res.status_code == 201, res.get_json()
    picture = res.get_json()
    assert picture["placeholder"] is False and picture["continued_from"] == shot["id"]
    with Image.open(io.BytesIO(client.get(f"/media/{picture['file']}").data)) as img:
        r, g, b = img.convert("RGB").getpixel((img.width // 2, img.height // 2))
    assert b > 150 and r < 80
    # Master: the song comes out at the streaming level.
    res = client.post(f"/api/jobs/{song['id']}/master", json={"preset": "music"})
    assert res.status_code == 201, res.get_json()
    assert res.get_json()["placeholder"] is False and abs(res.get_json()["lufs"] - (-14.0)) <= 1.5
    # Delete and Undo work as they do for any take.
    assert client.delete(f"/api/jobs/{song['id']}").get_json()["undo"] is True
    assert client.get(f"/media/{song['file']}").status_code == 404
    assert client.post(f"/api/jobs/{song['id']}/restore").status_code == 200
    assert client.get(f"/media/{song['file']}").data[:4] == b"RIFF"


def test_an_uploaded_click_track_sets_the_beat_of_the_cut(client, ffmpeg):
    import math
    import struct
    import wave

    rate, click = 22050, io.BytesIO()                            # ten seconds of clicks at exactly 120 beats per minute
    with wave.open(click, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        frames = bytearray()
        for n in range(rate * 10):
            since_beat = (n % (rate // 2)) / rate
            frames += struct.pack("<h", int(20000 * math.exp(-since_beat * 40) * math.sin(2 * math.pi * 880 * since_beat)))
        w.writeframes(bytes(frames))
    click.seek(0)
    track = send(client, "audio", click, "click.wav").get_json()
    still = make(client, model="z-image-turbo", prompt="a kite")
    body = {"clips": [{"id": still["id"], "hold": 2.2}, {"id": still["id"], "hold": 1.3}], "music": track["id"], "beat_sync": True}
    film = wait(client, client.post("/api/movie", json=body).get_json()["id"], timeout=90)
    assert film["status"] == "done", film
    assert abs(film["bpm"] - 120) < 2                            # found in the studio's copy of the upload
    assert abs(film["seconds"] - 3.5) < 0.3                      # 2.2 s snaps to 4 beats (2 s), 1.3 s to 3 beats (1.5 s)


# ---------- Sound finish ----------

def band_db(ffmpeg, path, freq, start, end):
    """How strong one frequency is between two times in a file's sound, read back with ffmpeg.

    In dB below full scale: a steady tone at half scale reads -6.
    """
    import math
    from array import array

    rate = 8000
    raw = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    samples = array("h")
    samples.frombytes(raw[: len(raw) // 2 * 2])
    part = samples[int(start * rate):int(end * rate)]
    turn = 2 * math.pi * freq / rate
    along = sum(v * math.cos(turn * i) for i, v in enumerate(part))
    across = sum(v * math.sin(turn * i) for i, v in enumerate(part))
    return 20 * math.log10(max(2 * math.hypot(along, across) / max(1, len(part)) / 32768, 1e-9))


def loudness(ffmpeg, path):
    """(integrated loudness in LUFS, true peak in dBTP) of a file's sound, from ffmpeg's EBU R128 meter."""
    told = subprocess.run([ffmpeg, "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af", "ebur128=peak=true",
                           "-f", "null", "-"], capture_output=True, text=True).stderr
    summary = told[told.rindex("Summary:"):]
    return float(re.search(r"I:\s+(-?[\d.]+) LUFS", summary)[1]), float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", summary)[1])


def pcm(ffmpeg, path):
    """Every sample of a file's sound, as bytes."""
    return subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-f", "s16le", "-"], capture_output=True, check=True).stdout


def picture(client, size=(320, 180)):
    """A small uploaded picture. It is real media, so a film made from it is not a placeholder."""
    return client.post("/api/upload", data={"image": (png_bytes(size), "p.png")}, content_type="multipart/form-data").get_json()


def cut_film(client, **body):
    """Cut a movie and wait for it. Returns the finished take and the path of its file."""
    res = client.post("/api/movie", json=body)
    assert res.status_code == 202, res.get_json()
    film = wait(client, res.get_json()["id"], timeout=120)
    assert film["status"] == "done", film
    return film, os.path.join(client.application.config["YARDI_OUT"], film["file"])


def test_music_ducks_under_the_voice(client, ffmpeg):
    import movie

    still = picture(client)
    song = send(client, "audio", tone_wav(seconds=4.0, freq=220.0), "song.wav").get_json()     # the music: a steady 220 Hz
    talk = send(client, "audio", tone_wav(seconds=3.0, freq=1000.0, level=0.4), "talk.wav", speech="1").get_json()
    # A 12-second film. The "voice" is a 1000 Hz tone from 4 s to 7 s, and the music runs all the way through.
    body = {"clips": [{"id": still["id"], "hold": 12}], "voice": talk["id"], "music": song["id"], "voice_start": 4}
    before, under, after = (1, 3), (4.5, 6.5), (8.5, 10.5)

    def music(path):
        return [band_db(ffmpeg, path, 220, *span) for span in (before, under, after)]

    plain, plain_path = cut_film(client, **body)                 # ducking not asked for
    flat = music(plain_path)
    assert plain["duck"] == 0 and max(flat) - min(flat) < 0.5    # one fixed level for the whole film
    assert abs(flat[0] - (-15.1)) < 0.5                          # half scale at the default volume of 0.35
    ducked, path = cut_film(client, **body, duck=0.5)
    assert ducked["duck"] == 0.5 and ducked["placeholder"] is False
    b, u, a = music(path)
    assert b - u >= 4 and a - u >= 4                             # the music is lower under the voice than around it,
    assert 11 < b - u < 16                                       # by about 13 dB at this amount,
    assert abs(b - flat[0]) < 0.5 and abs(a - flat[2]) < 0.5     # is untouched before the voice, and comes back after it
    spoken = band_db(ffmpeg, path, 1000, *under)
    assert abs(spoken - (-8.0)) < 0.5 and abs(spoken - band_db(ffmpeg, plain_path, 1000, *under)) < 0.3    # the voice itself is not changed
    assert abs(movie.probe(ffmpeg, path)[0] - movie.probe(ffmpeg, plain_path)[0]) < 0.05
    # The amount: a little moves the music a little, a lot moves it a lot.
    drops = {}
    for amount in (0.1, 1.0):
        b, u, a = music(cut_film(client, **body, duck=amount)[1])
        drops[amount] = b - u
        assert abs(a - b) < 0.5
    assert 4 <= drops[0.1] < 9 and drops[1.0] > drops[0.1] + 8, drops
    # The threshold follows the voice as measured: a voice four times quieter moves the music just as far.
    hushed = send(client, "audio", tone_wav(seconds=3.0, freq=1000.0, level=0.1), "hushed.wav", speech="1").get_json()
    b, u, a = music(cut_film(client, **dict(body, voice=hushed["id"]), duck=0.5)[1])
    assert 11 < b - u < 16 and abs(a - b) < 0.5
    # Ducking needs a voice and music. With one of them missing the setting is not kept.
    assert client.post("/api/movie", json={"clips": [still["id"]], "music": song["id"], "duck": 0.5}).get_json()["duck"] == 0


def test_voiceover_waits_for_the_title_card_and_the_music_ducks_from_there(client, ffmpeg):
    still = picture(client)
    song = send(client, "audio", tone_wav(seconds=4.0, freq=220.0), "song.wav").get_json()
    talk = send(client, "audio", tone_wav(seconds=3.0, freq=1000.0, level=0.4), "talk.wav", speech="1").get_json()
    body = {"clips": [{"id": still["id"], "hold": 6}], "voice": talk["id"], "music": song["id"], "duck": 0.5,
            "title": "Harbour", "title_card": True}
    card, speech, tail = (0.5, 2.5), (3.5, 5.5), (7, 8.5)        # a 3 s title card, then 6 s of picture
    film, path = cut_film(client, **body)
    assert film["voice_start"] is None and abs(film["seconds"] - 9) < 0.3 and "note" not in film
    assert band_db(ffmpeg, path, 1000, *card) < -60              # nobody talks over the title card
    assert band_db(ffmpeg, path, 1000, 2.7, 2.95) < -60 and band_db(ffmpeg, path, 1000, 3.05, 3.3) > -10    # the voice comes in as the card ends
    held, low, back = (band_db(ffmpeg, path, 220, *span) for span in (card, speech, tail))
    assert abs(held - back) < 0.5 and held - low >= 4            # the music holds its level over the card and drops with the voice
    # A start time of 0 is the old timing: the voice talks over the card, and the music is ducked there.
    early, early_path = cut_film(client, **body, voice_start=0)
    assert early["voice_start"] == 0 and band_db(ffmpeg, early_path, 1000, *card) > -10
    assert band_db(ffmpeg, early_path, 220, *tail) - band_db(ffmpeg, early_path, 220, *card) >= 4
    # A chosen time is used as given.
    late, late_path = cut_film(client, **body, voice_start=5)
    assert band_db(ffmpeg, late_path, 1000, 3.5, 4.9) < -60 and band_db(ffmpeg, late_path, 1000, 5.1, 7) > -10
    # A voice that would start after the last frame is never heard, and the take says so.
    never, never_path = cut_film(client, **body, voice_start=60)
    assert "not heard" in never["note"] and band_db(ffmpeg, never_path, 1000, 0, 9) < -60
    # Cut to the beat can shorten the card. At 90 beats a minute it holds for four beats, 2.67 s, and the voice follows it.
    beat = client.post("/api/beat", json={"style": "house", "bpm": 90, "bars": 4, "seed": 3}).get_json()
    synced, synced_path = cut_film(client, **dict(body, music=beat["id"], beat_sync=True, duck=0))
    assert synced["bpm"] == 90
    assert band_db(ffmpeg, synced_path, 1000, 2.2, 2.6) < -30 and band_db(ffmpeg, synced_path, 1000, 2.75, 2.95) > -12
    # A start time needs a voice.
    assert client.post("/api/movie", json={"clips": [still["id"]], "voice_start": 2}).get_json()["voice_start"] is None


def test_music_fades_in_and_out(client, ffmpeg):
    import movie

    still = picture(client)
    song = send(client, "audio", tone_wav(seconds=4.0, freq=220.0), "song.wav").get_json()
    body = {"clips": [{"id": still["id"], "hold": 10}], "music": song["id"]}
    plain, plain_path = cut_film(client, **body)
    level = band_db(ffmpeg, plain_path, 220, 4, 6)
    assert plain["fade_in"] == 0 and plain["fade_out"] == 0
    assert abs(band_db(ffmpeg, plain_path, 220, 0, 0.1) - level) < 1       # without a fade the music is at full level
    assert abs(band_db(ffmpeg, plain_path, 220, 9.8, 10.0) - level) < 1    # from the first frame to the last
    faded, path = cut_film(client, **body, fade_in=1, fade_out=1.5)
    assert faded["fade_in"] == 1 and faded["fade_out"] == 1.5
    assert abs(band_db(ffmpeg, path, 220, 4, 6) - level) < 0.5             # the body of the film is untouched
    assert abs(band_db(ffmpeg, path, 220, 8.0, 8.4) - level) < 0.5         # and so is everything up to 1.5 s before the end
    assert band_db(ffmpeg, path, 220, 9.8, 10.0) <= level - 15             # the last 0.2 s is at least 15 dB down
    assert band_db(ffmpeg, path, 220, 0, 0.1) <= level - 15                # and so is the opening
    assert abs(band_db(ffmpeg, path, 220, 9.2, 9.3) - (level - 6)) < 1.5   # half way down the fade, half the level
    assert abs(movie.probe(ffmpeg, path)[0] - movie.probe(ffmpeg, plain_path)[0]) < 0.05     # the film is no shorter
    # Fades longer than the film share it: on two seconds, five and five become one and one.
    short, short_path = cut_film(client, clips=[{"id": still["id"], "hold": 2}], music=song["id"], fade_in=5, fade_out=5)
    assert band_db(ffmpeg, short_path, 220, 0.9, 1.1) > level - 1.5
    assert band_db(ffmpeg, short_path, 220, 0, 0.1) <= level - 15 and band_db(ffmpeg, short_path, 220, 1.9, 2.0) <= level - 15
    # A fade needs music.
    assert client.post("/api/movie", json={"clips": [still["id"]], "fade_out": 2}).get_json()["fade_out"] == 0


def test_muting_the_clips_leaves_only_the_tracks(client, src, ffmpeg):
    import movie

    clip = made_by_ffmpeg(ffmpeg, src / "shot.mp4", *SMALL, *SINE, *H264, "-c:a", "aac", "-shortest")   # footage with a 440 Hz tone on it
    shot = send(client, "video", clip, "shot.mp4").get_json()
    song = send(client, "audio", tone_wav(seconds=4.0, freq=220.0), "song.wav").get_json()
    heard, path = cut_film(client, clips=[shot["id"]])
    assert heard["mute_clips"] is False and 0.07 < sound_level(ffmpeg, path) < 0.11      # the clip's own sound
    muted, muted_path = cut_film(client, clips=[shot["id"]], mute_clips=True)
    assert muted["mute_clips"] is True and sound_level(ffmpeg, muted_path) < 0.002
    seconds, has_sound = movie.probe(ffmpeg, muted_path)
    assert has_sound and abs(seconds - movie.probe(ffmpeg, path)[0]) < 0.05              # the same length, with a silent track
    r, g, b = frame_colour(ffmpeg, muted_path, 1.0)
    assert abs(r - 0x20) < 24 and abs(g - 0x60) < 24 and abs(b - 0xC0) < 24              # and the same picture
    mixed, mixed_path = cut_film(client, clips=[shot["id"]], music=song["id"])
    assert band_db(ffmpeg, mixed_path, 440, 0.5, 1.5) > -20 and band_db(ffmpeg, mixed_path, 220, 0.5, 1.5) > -17
    scored, scored_path = cut_film(client, clips=[shot["id"]], music=song["id"], mute_clips=True)
    assert band_db(ffmpeg, scored_path, 440, 0.5, 1.5) < -50                             # the clip's tone is gone,
    assert abs(band_db(ffmpeg, scored_path, 220, 0.5, 1.5) - band_db(ffmpeg, mixed_path, 220, 0.5, 1.5)) < 0.3   # the music is as it was


def test_film_is_levelled_to_the_target(client, ffmpeg):
    import movie

    still = picture(client)
    beat = client.post("/api/beat", json={"style": "house", "bars": 4, "seed": 3}).get_json()
    talk = send(client, "audio", tone_wav(seconds=11.0, freq=1000.0, level=0.05), "talk.wav", speech="1").get_json()
    # Twelve seconds, mixed far too quietly: a faint voice over a drum beat turned right down.
    quiet = {"clips": [{"id": still["id"], "hold": 12}], "voice": talk["id"], "music": beat["id"], "music_volume": 0.1}
    plain, plain_path = cut_film(client, **quiet)
    assert plain["loudness"] == "off" and "lufs" not in plain and "true_peak" not in plain
    assert loudness(ffmpeg, plain_path)[0] < -24                 # as mixed, it is nowhere near a target
    for choice, target in (("speech", -16.0), ("music", -14.0), ("auto", -16.0)):     # auto: there is a voice, so -16
        film, path = cut_film(client, **quiet, loudness=choice)
        heard, peak = loudness(ffmpeg, path)                     # the finished file, measured again here
        assert abs(heard - target) <= 1.5 and peak <= -1.0, (choice, heard, peak)
        assert film["loudness"] == choice and film["target_lufs"] == target
        assert abs(film["lufs"] - heard) <= 0.7 and abs(film["true_peak"] - peak) <= 0.5     # the take shows what the film measures
        assert film["lufs_before"] < -24 and abs(movie.probe(ffmpeg, path)[0] - 12) < 0.1
    # Automatic with no voice is a music video: -14. A film from a placeholder take is still marked as one.
    drawn = make(client, model="z-image-turbo", prompt="a harbour")
    video, video_path = cut_film(client, clips=[{"id": drawn["id"], "hold": 12}], music=beat["id"], loudness="auto")
    assert video["target_lufs"] == -14.0 and abs(loudness(ffmpeg, video_path)[0] - (-14.0)) <= 1.5
    assert loudness(ffmpeg, video_path)[1] <= -1.0 and video["placeholder"] is True
    # Two tracks near full scale add up to more than full scale. Levelled, the film is brought down and its peaks held.
    shout = send(client, "audio", tone_wav(seconds=11.0, freq=1000.0, level=0.9), "shout.wav", speech="1").get_json()
    blast = send(client, "audio", tone_wav(seconds=4.0, freq=220.0, level=0.9), "blast.wav").get_json()
    loud = {"clips": [{"id": still["id"], "hold": 12}], "voice": shout["id"], "music": blast["id"], "music_volume": 1.0}
    assert loudness(ffmpeg, cut_film(client, **loud)[1])[1] > 0          # as mixed, the peaks are over full scale
    tamed, tamed_path = cut_film(client, **loud, loudness="speech")
    heard, peak = loudness(ffmpeg, tamed_path)
    assert abs(heard - (-16.0)) <= 1.5 and peak <= -1.0
    assert -6 < tamed["lufs_before"] < -1                        # the limiter held the sum before it was measured: unheld it reads above 0
    # A silent film has nothing to level. It is written as it is, with no numbers on it.
    silent, silent_path = cut_film(client, clips=[{"id": still["id"], "hold": 2}], loudness="auto")
    assert "lufs" not in silent and "note" not in silent and sound_level(ffmpeg, silent_path) < 0.001
    assert abs(movie.probe(ffmpeg, silent_path)[0] - 2) < 0.1 and movie.probe(ffmpeg, silent_path)[1]


def test_the_limiter_holds_a_sum_over_full_scale(tmp_path, ffmpeg):
    import movie

    # Two tones at 0.9 of full scale add up to peaks of 1.8. The limiter holds them at 0.89, which is -1 dBFS.
    tones = ["-f", "lavfi", "-i", "sine=f=220:d=4", "-f", "lavfi", "-i", "sine=f=1000:d=4"]      # each at 1/8 of full scale
    summed = "[0:a]volume=7.2[a];[1:a]volume=7.2[b];[a][b]amix=inputs=2:normalize=0"
    raw = made_by_ffmpeg(ffmpeg, tmp_path / "raw.wav", *tones, "-filter_complex", summed, "-c:a", "pcm_f32le")
    held = made_by_ffmpeg(ffmpeg, tmp_path / "held.wav", *tones, "-filter_complex", f"{summed},{movie.LIMITER}", "-c:a", "pcm_f32le")
    assert loudness(ffmpeg, raw)[1] > 4                          # the sum itself peaks 5 dB over full scale
    assert -1.6 < loudness(ffmpeg, held)[1] <= -0.9              # held, and not scaled back up to full scale
    for freq in (220, 1000):                                     # both tones are still there, each 6 dB down from its -0.9 dB
        assert abs(band_db(ffmpeg, held, freq, 1, 3) - (-7.0)) < 1
    assert band_db(ffmpeg, held, 560, 1, 3) < band_db(ffmpeg, held, 1000, 1, 3) - 40     # and nothing new is added between them


def test_levelling_is_counted_in_the_progress_bar(client, tmp_path, ffmpeg):
    import movie

    still = picture(client)
    song = send(client, "audio", tone_wav(seconds=4.0, freq=220.0), "song.wav").get_json()
    film, _ = cut_film(client, clips=[{"id": still["id"], "hold": 4}], music=song["id"], loudness="music")
    marks = []
    again = movie.cut(ffmpeg, str(tmp_path), "again", film, marks.append)
    assert marks == [0.2, 0.4, 0.6, 0.8]             # the clip, the join, the mix, the measurement; the encode ends it
    assert again["lufs"] == film["lufs"] and (tmp_path / "again.mp4").exists()
    marks.clear()
    movie.cut(ffmpeg, str(tmp_path), "plain", dict(film, loudness="off"), marks.append)
    assert marks == [1 / 3, 2 / 3]                   # without levelling the bar moves as it always did
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".cut-")]     # the mix kept for measuring is gone


def test_with_the_sound_finish_off_the_mix_is_the_plain_one(client, src, ffmpeg):
    clip = made_by_ffmpeg(ffmpeg, src / "shot.mp4", *SMALL, *SINE, *H264, "-c:a", "aac", "-shortest")   # footage with a 440 Hz tone on it
    shot = send(client, "video", clip, "shot.mp4").get_json()
    still = picture(client, size=(320, 240))
    song = send(client, "audio", tone_wav(seconds=4.0, freq=220.0), "song.wav").get_json()
    talk = send(client, "audio", tone_wav(seconds=2.0, freq=1000.0), "talk.wav", speech="1").get_json()
    body = {"clips": [shot["id"], {"id": still["id"], "hold": 4}], "voice": talk["id"], "music": song["id"]}
    old, old_path = cut_film(client, **body)                     # a request as it was sent before there was a sound finish
    off, off_path = cut_film(client, **body, duck=0, fade_in=0, fade_out=0, voice_start=0, mute_clips=False, loudness="off")
    assert pcm(ffmpeg, old_path) == pcm(ffmpeg, off_path)        # every switch off: sample for sample the same sound
    blank, blank_path = cut_film(client, **body, duck="", fade_in="", fade_out="", voice_start="", loudness="")
    assert pcm(ffmpeg, blank_path) == pcm(ffmpeg, old_path)      # a blank box is the default too
    for film in (old, off, blank):
        assert (film["duck"], film["fade_in"], film["fade_out"], film["mute_clips"], film["loudness"]) == (0, 0, 0, False, "off")
        assert "lufs" not in film and "true_peak" not in film and "note" not in film
    # And it is the mix the studio has always made: the voice from the first frame, the clip's own sound
    # kept, and the music at one fixed level up to the last frame.
    assert abs(band_db(ffmpeg, old_path, 1000, 0.2, 1.8) - (-6.0)) < 0.5         # the voice at half scale, as recorded
    assert band_db(ffmpeg, old_path, 1000, 2.5, 5.5) < -60
    assert abs(band_db(ffmpeg, old_path, 440, 0.2, 1.8) - (-18.1)) < 1           # the clip's tone at an eighth of full scale
    for span in ((0.2, 1.8), (2.5, 5.5), (5.8, 6.0)):
        assert abs(band_db(ffmpeg, old_path, 220, *span) - (-15.1)) < 0.5, span  # under the voice, after it, and at the very end


def test_sound_finish_rules(client, ffmpeg):
    still = picture(client)
    song = send(client, "audio", tone_wav(seconds=2.0, freq=220.0), "song.wav").get_json()
    talk = send(client, "audio", tone_wav(seconds=1.0, freq=1000.0), "talk.wav", speech="1").get_json()
    refused = [
        ({"duck": "a lot"}, "Ducking"), ({"duck": 1.5}, "Ducking"), ({"duck": -0.1}, "Ducking"), ({"duck": True}, "Ducking"),
        ({"duck": float("nan")}, "Ducking"), ({"duck": {"amount": 1}}, "Ducking"),
        ({"fade_in": -1}, "A fade"), ({"fade_in": [1]}, "A fade"), ({"fade_out": 5.5}, "A fade"), ({"fade_out": "slow"}, "A fade"),
        ({"fade_out": float("inf")}, "A fade"),
        ({"voice_start": 601}, "voiceover can start"), ({"voice_start": "later"}, "voiceover can start"), ({"voice_start": -1}, "voiceover can start"),
        ({"mute_clips": "yes"}, "true or false"), ({"mute_clips": 1}, "true or false"),
        ({"loudness": "broadcast"}, "level the film"), ({"loudness": -14}, "level the film"), ({"loudness": ["auto"]}, "level the film"),
    ]
    for extra, words in refused:
        res = client.post("/api/movie", json={"clips": [still["id"]], "voice": talk["id"], "music": song["id"], **extra})
        assert res.status_code == 400 and words in res.get_json()["error"], (extra, res.get_json())
    assert all(j["kind"] != "movie" for j in client.get("/api/jobs").get_json()["jobs"])      # nothing was queued
    # The edges of each range are fine, and a number may arrive as text, the way a page's number box sends it.
    kept = client.post("/api/movie", json={"clips": [still["id"]], "voice": talk["id"], "music": song["id"], "duck": 1,
                                           "fade_in": "0.5", "fade_out": 5, "voice_start": "600", "mute_clips": True, "loudness": "music"})
    assert kept.status_code == 202, kept.get_json()
    job = kept.get_json()
    assert (job["duck"], job["fade_in"], job["fade_out"], job["voice_start"]) == (1.0, 0.5, 5.0, 600.0)
    assert job["mute_clips"] is True and job["loudness"] == "music"
    done = wait(client, job["id"], timeout=120)
    assert done["status"] == "done" and "not heard" in done["note"]      # a voice set to start ten minutes into a 3 s film


def test_loudness_is_read_the_same_way_for_takes_and_films(tmp_path, ffmpeg):
    import json

    import movie

    tone = tmp_path / "tone.wav"
    tone.write_bytes(tone_wav(seconds=5.0, level=0.5).read())
    stats = movie.measure(ffmpeg, str(tone))
    assert abs(stats["input_i"] - loudness(ffmpeg, tone)[0]) < 0.5       # the same answer as ffmpeg's own meter
    assert abs(stats["input_tp"] - (-6.0)) < 0.3                         # half scale is 6 dB under full scale
    # Levelling is one gain for the whole film, then a limiter. Turning down is never held back.
    assert movie.level_gain({"input_i": -10.0, "input_tp": -1.0}, -16.0) == -6.0
    assert movie.level_gain({"input_i": -20.0, "input_tp": -9.0}, -16.0) == 4.0          # room to spare: all the way up
    # Turning up stops where the loudest moment would go more than MAX_SHAVE into the limiter...
    assert movie.level_gain({"input_i": -30.0, "input_tp": -3.0}, -14.0) == movie.LIMIT_DB + movie.MAX_SHAVE + 3.0
    # ...and never passes MAX_GAIN, so faint hiss is not made into the film's sound.
    assert movie.level_gain({"input_i": -54.0, "input_tp": -49.0}, -14.0) == movie.MAX_GAIN
    assert movie.level_filter({"input_i": -20.0, "input_tp": -9.0}, -16.0) == "volume=4.00dB,alimiter=limit=0.7943:level=false"
    assert movie.limiter(ffmpeg, -2.0).startswith("alimiter=limit=0.7943:level=false")
    # Silence has no loudness. loudnorm prints -inf for it, which is not a number a take can carry.
    hush = tmp_path / "hush.wav"
    hush.write_bytes(tone_wav(seconds=3.0, level=0.0).read())
    quiet = movie.measure(ffmpeg, str(hush))
    assert "input_i" not in quiet and "input_tp" not in quiet and movie.level_filter(quiet, -16.0) is None
    assert movie.level_gain(quiet, -16.0) is None
    mastered = movie.master(ffmpeg, str(hush), str(tmp_path / "mastered.wav"), "music")
    assert mastered["lufs"] is None and mastered["lufs_before"] is None
    json.dumps(mastered, allow_nan=False)                                # it can be stored and sent as JSON
    assert movie.measure(ffmpeg, str(tmp_path / "missing.wav")) == {}
    assert movie.film_target({"loudness": "auto", "voice_file": "v.wav"}) == -16.0
    assert movie.film_target({"loudness": "auto"}) == -14.0 and movie.film_target({}) is None


# ---------- Faults a review found in uploads ----------

def frame_count(ffmpeg, path):
    """How many picture frames a file holds, counted by decoding it."""
    text = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
                          capture_output=True, text=True).stderr
    return int(re.findall(r"frame=\s*(\d+)", text)[-1])


def flash_and_click(ffmpeg, path, rate, picture=4.0, sound=4.0, at=2.0):
    """Footage that turns from black to white at `at` seconds, with a tone that starts at the same moment."""
    return made_by_ffmpeg(
        ffmpeg, path,
        "-f", "lavfi", "-i", f"color=c=black:s=64x48:r={rate}:d={picture}",
        "-f", "lavfi", "-i", f"sine=f=1000:d={sound}",
        "-vf", f"drawbox=x=0:y=0:w=64:h=48:color=white:t=fill:enable='gte(t,{at})'",
        "-af", f"volume=0:enable='lt(t,{at})'", "-c:v", "ffv1", "-c:a", "pcm_s16le")


def flash_and_click_times(ffmpeg, path):
    """When the picture turns white and when the tone starts, in seconds, read back by decoding the file."""
    from array import array

    grey = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                          capture_output=True, check=True).stdout
    raw = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-ac", "1", "-ar", "48000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    sound = array("h")
    sound.frombytes(raw[: len(raw) // 2 * 2])
    flash = next(i for i, value in enumerate(grey) if value > 128) / 24
    click = next(i for i, value in enumerate(sound) if abs(value) > 1000) / 48000
    return flash, click


@pytest.mark.parametrize("rate", [24, 25, 30, 60])
def test_footage_at_any_frame_rate_keeps_its_length_and_its_sync(client, tmp_path, src, ffmpeg, rate):
    take = send(client, "video", flash_and_click(ffmpeg, src / "clip.mkv", rate), "clip.mkv").get_json()
    kept = tmp_path / take["file"]
    assert take["seconds"] == 4.0, take                   # a 4.0 s clip is still 4.0 s
    assert frame_count(ffmpeg, kept) == 96                # 4 s at the studio's 24 frames a second, and no more
    flash, click = flash_and_click_times(ffmpeg, kept)
    assert abs(flash - 2.0) <= 1 / 24 + 0.005 and abs(click - 2.0) <= 0.03, (flash, click)
    assert abs(flash - click) <= 1 / 24 + 0.005, (flash, click)       # picture and sound are still together


def test_continue_takes_the_very_last_frame_even_when_the_sound_runs_on(client, tmp_path, src, ffmpeg):
    from PIL import Image

    def last_colour(take):
        res = client.post(f"/api/jobs/{take['id']}/last-frame", json={})
        assert res.status_code == 201, res.get_json()
        with Image.open(tmp_path / res.get_json()["file"]) as img:
            return img.convert("RGB").resize((1, 1)).getpixel((0, 0))

    def footage(name, picture, sound):
        # red throughout, green for its last tenth of a second only
        return made_by_ffmpeg(
            ffmpeg, src / name,
            "-f", "lavfi", "-i", f"color=c=red:s=64x48:r=24:d={picture}", "-f", "lavfi", "-i", f"sine=f=440:d={sound}",
            "-vf", f"drawbox=x=0:y=0:w=64:h=48:color=lime:t=fill:enable='gte(t,{picture - 0.1})'",
            "-c:v", "ffv1", "-c:a", "pcm_s16le")

    for name, picture, sound in (("even.mkv", 3.0, 3.0), ("tail.mkv", 3.0, 3.25), ("long-tail.mkv", 2.0, 4.0)):
        take = send(client, "video", footage(name, picture, sound), name).get_json()
        r, g, b = last_colour(take)
        assert g > 150 and r < 100, (name, (r, g, b))     # the last frame, not one from a moment earlier


def test_a_forged_tag_cannot_shrink_the_frame_the_studio_sees(client, tmp_path, src, ffmpeg, monkeypatch):
    import movie

    wide = made_by_ffmpeg(ffmpeg, src / "wide.mkv", "-f", "lavfi", "-i", "color=c=red:s=8200x64:r=24:d=1", "-c:v", "ffv1")
    assert send(client, "video", wide, "wide.mkv").status_code == 400
    forged = [
        "x), 16x16 (",                                            # a size, placed before ffmpeg's own
        "x): Video: h264, 16x16 \n  Stream #0:9(y",               # a whole line of its own, placed first
    ]
    for i, language in enumerate(forged):
        tagged = made_by_ffmpeg(ffmpeg, src / f"tagged{i}.mkv", "-i", wide, "-c", "copy", "-metadata:s:v:0", f"language={language}")
        found = movie.inspect(ffmpeg, tagged)
        assert (found["width"], found["height"]) == (8200, 64), found
        res = send(client, "video", tagged, "clip.mkv")
        assert res.status_code == 400 and "8192 pixels" in res.get_json()["error"], language
    # The decoder itself refuses a frame over the pixel limit, whatever the report says about its size.
    small = made_by_ffmpeg(ffmpeg, src / "small.mkv", "-f", "lavfi", "-i", "color=c=red:s=320x240:r=24:d=1", *SINE, "-shortest",
                           "-c:v", "ffv1", "-c:a", "pcm_s16le")
    assert send(client, "video", small, "small.mkv").status_code == 201
    at = movie.UPLOAD_INPUT.index("-max_pixels") + 1
    monkeypatch.setattr(movie, "UPLOAD_INPUT", movie.UPLOAD_INPUT[:at] + ["10000"] + movie.UPLOAD_INPUT[at + 1:])
    found = movie.inspect(ffmpeg, small)
    assert found["too_big"] and not found["video"]
    assert not movie.bring_in(ffmpeg, small, str(src / "copy.mp4"), {**found, "video": True}, True, 10)
    res = send(client, "video", small, "small.mkv")           # refused as too large, not kept as its sound alone
    assert res.status_code == 400 and "8192 pixels" in res.get_json()["error"]
    assert len(client.get("/api/jobs").get_json()["jobs"]) == 1


def test_the_studio_copy_carries_no_stream_tags(client, tmp_path, src, ffmpeg):
    tagged = made_by_ffmpeg(ffmpeg, src / "named.mkv", "-f", "lavfi", "-i", "color=c=red:s=64x48:r=24:d=1", *SINE, "-shortest",
                            "-c:v", "ffv1", "-c:a", "pcm_s16le", "-metadata:s:v:0", "title=PRIVATE-NOTE", "-metadata:s:a:0", "title=PRIVATE-NOTE")
    assert b"PRIVATE-NOTE" in open(tagged, "rb").read()
    take = send(client, "video", tagged, "named.mkv").get_json()
    assert b"PRIVATE-NOTE" not in (tmp_path / take["file"]).read_bytes()


def test_mastering_a_silent_or_tiny_upload_leaves_the_reel_readable(client, ffmpeg, src):
    import json

    silent = made_by_ffmpeg(ffmpeg, src / "silent.wav", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "3")
    for source, name in ((tone_wav(seconds=0.3), "kick.wav"), (silent, "silent.wav")):
        take = send(client, "audio", source, name).get_json()
        mastered = client.post(f"/api/jobs/{take['id']}/master", json={"preset": "music"})
        assert mastered.status_code == 201 and mastered.get_json()["lufs"] is None, name   # nothing to measure, and it says so

    def strict(text):       # the browser's JSON.parse refuses Infinity and NaN; so does this
        return json.loads(text, parse_constant=lambda word: pytest.fail(f"{word} is not JSON"))

    assert len(strict(client.get("/api/jobs").get_data(as_text=True))["jobs"]) == 4


# ---------- Sync across cuts ----------

def edges(values, threshold):
    """The positions where a signal rises through a threshold."""
    return [i for i in range(1, len(values)) if values[i] > threshold >= values[i - 1]]


def film_onsets(ffmpeg, path):
    """When the picture turns white and when a tone starts, for every such moment in a film, in seconds.

    Also returns the film's picture length and sound length. The sound is read sample after sample,
    the way a player that plays without stopping hears it, so a hole in the track shows as a shift.
    """
    from array import array

    grey = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-vf", "scale=1:1", "-fps_mode", "passthrough",
                           "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    raw = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-ac", "1", "-ar", "48000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    sound = array("h")
    sound.frombytes(raw[: len(raw) // 2 * 2])
    block = 240                                             # 5 ms of sound
    level = [max(abs(v) for v in sound[i:i + block]) for i in range(0, len(sound) - block, block)]
    return ([i / 24 for i in edges(grey, 128)], [i * block / 48000 for i in edges(level, 1000)],
            len(grey) / 24, len(sound) / 48000)


def test_sound_and_picture_stay_together_across_cuts(client, src, ffmpeg):
    # Six clips, each black then white with a tone that starts as the picture turns white, 1.0 s in.
    takes = [send(client, "video", flash_and_click(ffmpeg, src / f"c{i}.mkv", 30, picture=2.0, sound=2.0, at=1.0), "c.mkv").get_json()
             for i in range(6)]
    film, path = cut_film(client, clips=[t["id"] for t in takes])
    flashes, clicks, picture_seconds, sound_seconds = film_onsets(ffmpeg, path)
    assert len(flashes) == len(clicks) == 6, (flashes, clicks)
    assert abs(picture_seconds - 12.0) < 0.001 and abs(sound_seconds - 12.0) < 0.03     # 288 frames; the sound is as long
    apart = [click - flash for flash, click in zip(flashes, clicks)]
    assert all(abs(flash - (2 * i + 1)) <= 1 / 24 + 0.005 for i, flash in enumerate(flashes)), flashes
    assert all(abs(gap) <= 1 / 24 + 0.005 for gap in apart), apart          # together at every clip
    assert max(apart) - min(apart) <= 0.01, apart                           # and no further apart at the last than the first


def test_a_clip_whose_sound_ends_early_leaves_no_hole_in_the_film(client, src, ffmpeg):
    # Each clip's own tone stops half a second before its picture does. The song must play on through that.
    takes = [send(client, "video", flash_and_click(ffmpeg, src / f"s{i}.mkv", 30, picture=2.0, sound=1.5, at=1.0), "s.mkv").get_json()
             for i in range(4)]
    song = send(client, "audio", tone_wav(seconds=10.0, freq=660.0, level=0.5), "song.wav").get_json()
    film, path = cut_film(client, clips=[t["id"] for t in takes], music=song["id"], music_volume=1.0)
    flashes, clicks, picture_seconds, sound_seconds = film_onsets(ffmpeg, path)
    assert abs(picture_seconds - 8.0) < 0.001 and abs(sound_seconds - 8.0) < 0.03
    for i in range(4):                                       # the song is there in each clip's quiet last half second
        assert band_db(ffmpeg, path, 660, 2 * i + 1.6, 2 * i + 1.95) > -12, i
    # Each clip's own tone is still where its picture is: silent before the flash, sounding after it,
    # and gone for the last half second. The song would hide a plain loudness check, so this reads the tone's own pitch.
    assert flashes == [1.0, 3.0, 5.0, 7.0]
    for i in range(4):
        assert band_db(ffmpeg, path, 1000, 2 * i + 1.1, 2 * i + 1.45) > -30, i
        assert band_db(ffmpeg, path, 1000, 2 * i + 0.1, 2 * i + 0.9) < -50, i
        assert band_db(ffmpeg, path, 1000, 2 * i + 1.6, 2 * i + 1.95) < -50, i


# ---------- Picture finish: transitions, film fades and looks ----------

def coloured(client, colour, size=(320, 180)):
    """An uploaded still of one flat colour. Returns its take id."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, "PNG")
    buf.seek(0)
    return client.post("/api/upload", data={"image": (buf, "c.png")}, content_type="multipart/form-data").get_json()["id"]


def frame_colours(ffmpeg, path):
    """The average (r, g, b) of every frame of a film, in order."""
    raw = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-vf", "scale=1:1", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return [tuple(raw[i:i + 3]) for i in range(0, len(raw) - 2, 3)]


def near(colour, wanted, by=22):
    return all(abs(a - b) <= by for a, b in zip(colour, wanted))


def test_config_lists_transitions_and_looks(client, ffmpeg):
    cfg = client.get("/api/config").get_json()
    assert {"fade", "fadeblack", "dissolve"} <= {t["id"] for t in cfg["transitions"]}
    assert [look["id"] for look in cfg["looks"]][:2] == ["none", "vintage"] and not any(look["yours"] for look in cfg["looks"])


def test_a_crossfade_blends_two_clips_and_shortens_the_film(client, ffmpeg):
    red, blue = coloured(client, "red"), coloured(client, "blue")
    clips = [{"id": red, "hold": 2}, {"id": blue, "hold": 2}]
    plain, plain_path = cut_film(client, clips=clips)
    frames = frame_colours(ffmpeg, plain_path)
    assert len(frames) == 96 and near(frames[47], (255, 0, 0)) and near(frames[48], (0, 0, 255))   # a cut: one frame to the next
    soft, soft_path = cut_film(client, clips=clips, transition="fade", transition_seconds=1.0)
    frames = frame_colours(ffmpeg, soft_path)
    assert len(frames) == 72 and soft["seconds"] == 3.0          # the two clips share one second
    assert near(frames[12], (255, 0, 0)) and near(frames[60], (0, 0, 255))
    assert near(frames[36], (128, 0, 128))                       # halfway through, half of each
    assert frames[30][0] > frames[36][0] > frames[42][0] and frames[30][2] < frames[36][2] < frames[42][2]
    assert "note" not in soft


def test_a_clip_can_choose_its_own_join(client, ffmpeg):
    red, blue, green = coloured(client, "red"), coloured(client, "blue"), coloured(client, (0, 255, 0))
    clips = [{"id": red, "hold": 2, "transition": "cut"}, {"id": blue, "hold": 2}, {"id": green, "hold": 2}]
    film, path = cut_film(client, clips=clips, transition="fade", transition_seconds=1.0)
    frames = frame_colours(ffmpeg, path)
    assert len(frames) == 120                                    # 144 frames, less the one second two clips share
    assert near(frames[47], (255, 0, 0)) and near(frames[48], (0, 0, 255))      # red to blue is a cut, as that clip asked
    assert near(frames[84], (0, 128, 128), by=30)                # blue to green takes the film's crossfade


def test_a_transition_longer_than_half_a_clip_is_shortened_and_says_so(client, ffmpeg):
    red, blue = coloured(client, "red"), coloured(client, "blue")
    film, path = cut_film(client, clips=[{"id": red, "hold": 1}, {"id": blue, "hold": 1}], transition="fade", transition_seconds=2.0)
    assert len(frame_colours(ffmpeg, path)) == 36                # 48 frames, sharing the 12 that half a clip allows
    assert "shortened" in film["note"]


def test_the_film_fades_in_from_black_and_out_to_black_with_its_sound(client, ffmpeg):
    red = coloured(client, "red")
    song = send(client, "audio", tone_wav(seconds=6.0, freq=660.0, level=0.5), "song.wav").get_json()
    film, path = cut_film(client, clips=[{"id": red, "hold": 4}], music=song["id"], music_volume=1.0,
                          film_fade_in=1.0, film_fade_out=1.0)
    frames = frame_colours(ffmpeg, path)
    assert len(frames) == 96 and film["seconds"] == 4.0
    assert max(frames[0]) <= 12 and max(frames[-1]) <= 12        # black at both ends
    assert near(frames[48], (255, 0, 0))
    assert frames[6][0] < frames[12][0] < frames[18][0] and frames[76][0] > frames[84][0] > frames[92][0]
    body = band_db(ffmpeg, path, 660, 1.5, 2.5)
    assert band_db(ffmpeg, path, 660, 0.0, 0.15) < body - 12 and band_db(ffmpeg, path, 660, 3.85, 4.0) < body - 12
    plain, plain_path = cut_film(client, clips=[{"id": red, "hold": 4}], music=song["id"], music_volume=1.0)
    assert near(frame_colours(ffmpeg, plain_path)[0], (255, 0, 0))             # without the setting there is no fade


def test_a_look_grades_the_clips_and_leaves_the_cards_alone(client, ffmpeg):
    red = coloured(client, "red")
    body = dict(clips=[{"id": red, "hold": 1}], title="Harbour", title_card=True)
    plain, plain_path = cut_film(client, **body)
    mono, mono_path = cut_film(client, **body, look="mono")
    before, after = frame_colours(ffmpeg, plain_path), frame_colours(ffmpeg, mono_path)
    assert len(before) == len(after) == 96                       # a three-second card, then the still
    assert near(before[90], (255, 0, 0)) and max(after[90]) - min(after[90]) <= 8 and 40 < after[90][0] < 120   # red became grey
    assert near(after[10], before[10], by=3)                     # the title card keeps its own colours
    assert mono["look"] == "mono" and plain["look"] == "none"


@pytest.mark.parametrize("extra, word", [
    ({"transition": "sparkle"}, "transition"),
    ({"transition": "fade", "transition_seconds": 9}, "transition lasts"),
    ({"film_fade_in": 99}, "fade"),
    ({"film_fade_out": "slow"}, "fade"),
    ({"look": "nope"}, "look"),
    ({"look": "../../etc/passwd"}, "look"),
])
def test_picture_finish_refuses_bad_settings(client, ffmpeg, extra, word):
    red = coloured(client, "red")
    res = client.post("/api/movie", json={"clips": [red], **extra})
    assert res.status_code == 400 and word in res.get_json()["error"], res.get_json()
    bad_clip = client.post("/api/movie", json={"clips": [{"id": red, "transition": "sparkle"}]})
    assert bad_clip.status_code == 400 and "transition" in bad_clip.get_json()["error"]


def cube_text(change, side=2, extra=""):
    """A .cube colour table of `side` points a side that maps each colour through `change`."""
    points = [i / (side - 1) for i in range(side)]
    rows = "".join("%.6f %.6f %.6f\n" % change(r, g, b) for b in points for g in points for r in points)
    return f"{extra}LUT_3D_SIZE {side}\n{rows}"


def add_cube(client, text, name="look.cube"):
    return client.post("/api/looks", data={"cube": (io.BytesIO(text.encode()), name)}, content_type="multipart/form-data")


def test_a_colour_file_becomes_a_look(client, tmp_path, ffmpeg):
    invert = lambda r, g, b: (1 - r, 1 - g, 1 - b)
    added = add_cube(client, cube_text(invert, extra='TITLE "x\'; touch owned"\n# a comment\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n'),
                     name="../../My Look.cube")
    assert added.status_code == 201, added.get_json()
    look = added.get_json()
    assert look["name"] == "My Look" and look["yours"] and re.fullmatch(r"[0-9a-f]{32}", look["id"])
    # The studio keeps its own writing of the table, under its own name: the size and the rows, nothing else.
    kept = (tmp_path / ".looks" / (look["id"] + ".cube")).read_text().splitlines()
    assert kept[0] == "LUT_3D_SIZE 2" and len(kept) == 9 and all(re.fullmatch(r"[\d. -]+", row) for row in kept[1:])
    assert client.get(f"/media/.looks/{look['id']}.cube").status_code == 404
    assert look["id"] in [entry["id"] for entry in client.get("/api/looks").get_json()["looks"]]
    red = coloured(client, "red")
    film, path = cut_film(client, clips=[{"id": red, "hold": 1}], look=look["id"])
    assert near(frame_colours(ffmpeg, path)[12], (0, 255, 255))                # red, inverted
    # A second app on the same folder still has the look: it survives a restart.
    again = create_app(out_dir=str(tmp_path), engine=PreviewEngine()).test_client()
    assert look["id"] in [entry["id"] for entry in again.get("/api/looks").get_json()["looks"]]
    assert client.delete(f"/api/looks/{look['id']}").status_code == 200
    assert not (tmp_path / ".looks" / (look["id"] + ".cube")).exists()
    gone = client.post("/api/movie", json={"clips": [red], "look": look["id"]})
    assert gone.status_code == 400 and "look" in gone.get_json()["error"]
    assert client.delete("/api/looks/mono").status_code == 400                 # a built-in look stays
    assert client.delete(f"/api/looks/{look['id']}").status_code == 404


@pytest.mark.parametrize("text", [
    "not a colour table at all\n",
    "LUT_1D_SIZE 2\n0 0 0\n1 1 1\n",                                           # a 1D table
    "LUT_3D_SIZE 2\n" + "0 0 0\n" * 7,                                         # a row short
    "LUT_3D_SIZE 2\n" + "0 0 0\n" * 9,                                         # a row too many
    "LUT_3D_SIZE 2\n" + "0 0 nan\n" * 8,
    "LUT_3D_SIZE 2\n" + "0 0 1e400\n" * 8,
    "LUT_3D_SIZE 2\n" + "0 0\n" * 8,                                           # two numbers to a row
    "LUT_3D_SIZE 999\n",                                                       # far over the largest table
    "LUT_3D_SIZE 2\nDOMAIN_MAX 2 2 2\n" + "0 0 0\n" * 8,                       # a range this studio does not read
    "LUT_3D_SIZE 2\n" + "0 0 0; rm -rf ~\n" * 8,
])
def test_a_file_that_is_not_a_plain_colour_table_is_refused(client, tmp_path, text):
    res = add_cube(client, text)
    assert res.status_code == 400 and "colour table" in res.get_json()["error"]
    assert client.get("/api/looks").get_json()["looks"] == client.get("/api/config").get_json()["looks"]
    assert not (tmp_path / ".looks").exists() or list((tmp_path / ".looks").iterdir()) == []


def test_a_look_can_be_previewed_on_a_take(client, ffmpeg):
    from PIL import Image

    red = coloured(client, "red", size=(640, 360))
    plain = client.get(f"/api/jobs/{red}/look-preview")
    mono = client.get(f"/api/jobs/{red}/look-preview?look=mono")
    assert plain.status_code == mono.status_code == 200 and mono.mimetype == "image/png"
    with Image.open(io.BytesIO(plain.data)) as img:
        assert img.size == (320, 180) and near(img.convert("RGB").getpixel((10, 10)), (255, 0, 0))   # shrunk to a preview
    with Image.open(io.BytesIO(mono.data)) as img:
        r, g, b = img.convert("RGB").getpixel((10, 10))
        assert max(r, g, b) - min(r, g, b) <= 8 and 40 < r < 120
    assert client.get(f"/api/jobs/{red}/look-preview?look=nope").status_code == 400
    assert client.get("/api/jobs/nope/look-preview?look=mono").status_code == 404
    sound = send(client, "audio", tone_wav(seconds=1.0), "a.wav").get_json()
    assert client.get(f"/api/jobs/{sound['id']}/look-preview?look=mono").status_code == 400


def test_transitions_keep_a_film_on_the_beat(client, ffmpeg):
    beat = client.post("/api/beat", json={"style": "house", "bpm": 120, "bars": 8, "seed": 2}).get_json()
    red, blue = coloured(client, "red"), coloured(client, "blue")
    body = dict(clips=[{"id": red, "hold": 2}, {"id": blue, "hold": 2}], music=beat["id"], beat_sync=True)
    plain, plain_path = cut_film(client, **body)
    soft, soft_path = cut_film(client, **body, transition="fade", transition_seconds=0.5)
    cut_frames, soft_frames = frame_colours(ffmpeg, plain_path), frame_colours(ffmpeg, soft_path)
    assert len(cut_frames) == len(soft_frames) == 96 and soft["bpm"] == 120      # the transition did not shorten the film
    assert near(cut_frames[47], (255, 0, 0)) and near(cut_frames[48], (0, 0, 255))
    assert near(soft_frames[48], (128, 0, 128), by=30)           # the middle of the crossfade sits on the beat, at 2.0 s
    assert near(soft_frames[40], (255, 0, 0)) and near(soft_frames[56], (0, 0, 255))


# ---------- Faults a review found in the sound finish ----------

def bar_levels(ffmpeg, path, seconds=1.0):
    """The level of each stretch of a film's sound, in dB below full scale."""
    import math
    from array import array

    raw = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-ac", "1", "-ar", "48000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    sound = array("h")
    sound.frombytes(raw[: len(raw) // 2 * 2])
    size = int(seconds * 48000)
    return [20 * math.log10(max(1e-9, (sum(v * v for v in sound[i:i + size]) / size) ** 0.5 / 32768))
            for i in range(0, len(sound) - size + 1, size)], len(sound) / 48000


def test_a_levelled_film_keeps_all_of_its_sound(client, ffmpeg):
    # 128 frames, 5.333 s: a length that is not a whole number of tenths of a second, with a beat as its sound.
    beat = client.post("/api/beat", json={"style": "boom-bap", "bpm": 90, "bars": 8, "seed": 1}).get_json()
    a, b = coloured(client, "red"), coloured(client, "blue")
    body = dict(clips=[a, b], music=beat["id"], beat_sync=True)
    plain, plain_path = cut_film(client, **body, loudness="off")
    level, level_path = cut_film(client, **body, loudness="auto")
    frames = len(frame_colours(ffmpeg, level_path))
    assert frames == len(frame_colours(ffmpeg, plain_path)) == 128
    for path in (plain_path, level_path):
        assert abs(bar_levels(ffmpeg, path)[1] - frames / 24) < 0.03          # the sound is as long as the picture
    assert abs(level["lufs"] - (-14.0)) <= 1.5 and level["true_peak"] <= -1.0


def test_levelling_turns_the_whole_film_up_by_one_amount(client, src, ffmpeg):
    # Twelve seconds of music, five of a quiet speech-like voice over ducked music, then music again.
    # The film has to come up by several dB, which a beat's peaks do not allow without a limiter.
    # Levelled, every stretch must gain the same: the music after the voice as much as the music before it.
    talk = made_by_ffmpeg(ffmpeg, src / "talk.wav", "-f", "lavfi", "-i", "anoisesrc=color=pink:d=5:r=48000:seed=7", "-af",
                          "highpass=f=700:p=2,highpass=f=700:p=2,lowpass=f=3000,"
                          "volume='if(between(t,1.9,3.1),0,2.5*(0.55+0.45*sin(2*PI*4*t)))':eval=frame", "-c:a", "pcm_s16le")
    voice = send(client, "audio", talk, "talk.wav", speech="1").get_json()
    beat = client.post("/api/beat", json={"style": "trap", "bars": 16, "seed": 1}).get_json()
    red, blue = coloured(client, "red"), coloured(client, "blue")
    body = dict(clips=[{"id": red, "hold": 15}, {"id": blue, "hold": 15}], music=beat["id"], voice=voice["id"],
                voice_start=12, duck=0.5, music_volume=0.35)
    plain, plain_path = cut_film(client, **body, loudness="off")
    level, level_path = cut_film(client, **body, loudness="auto")
    before, after = bar_levels(ffmpeg, plain_path, 2.0)[0], bar_levels(ffmpeg, level_path, 2.0)[0]
    gains = [b - a for a, b in zip(before, after)]
    assert len(gains) == 15 and gains[0] > 1.0, gains                # the film did have to come up
    music_only = gains[:6] + gains[9:]                               # the voice is heard from 12 s to 17 s
    assert max(music_only) - min(music_only) <= 0.5, gains           # the music comes back exactly as loud as it left
    for under_the_voice in gains[6:9]:                               # the limiter may hold the loudest stretch a little
        assert gains[0] - 2.0 <= under_the_voice <= gains[0] + 0.2, gains
    assert level["true_peak"] <= -1.0 and level["lufs"] <= -15.0     # under its ceiling, and not past its target


def test_levelling_does_not_turn_room_noise_into_the_soundtrack(client, src, ffmpeg):
    hiss = made_by_ffmpeg(ffmpeg, src / "room.mkv", "-f", "lavfi", "-i", "color=c=red:s=64x48:r=24:d=6",
                          "-f", "lavfi", "-i", "anoisesrc=d=6:a=0.002:c=white", "-c:v", "ffv1", "-c:a", "pcm_s16le")
    clip = send(client, "video", hiss, "room.mkv").get_json()
    plain, plain_path = cut_film(client, clips=[clip["id"]], loudness="off")
    level, level_path = cut_film(client, clips=[clip["id"]], loudness="auto")
    quiet, loud = loudness(ffmpeg, plain_path)[0], loudness(ffmpeg, level_path)[0]
    assert quiet < -45 and abs((loud - quiet) - 20) < 1.5            # turned up by 20 dB and no more
    assert loud < -25 and "very quiet" in level["note"]              # and the film says so


def test_a_number_too_large_to_hold_is_refused_not_a_crash(client, ffmpeg):
    red = coloured(client, "red")
    huge = int("9" * 400)                                            # a whole number no float can hold
    for key in ("duck", "fade_in", "fade_out", "voice_start", "film_fade_in", "film_fade_out", "music_volume",
                "still_seconds", "transition_seconds"):
        res = client.post("/api/movie", json={"clips": [red], "transition": "fade", key: huge})
        assert res.status_code == 400 and res.get_json()["error"], key
    for key in ("hold", "start", "length", "transition_seconds"):
        res = client.post("/api/movie", json={"clips": [{"id": red, "transition": "fade", key: huge}]})
        assert res.status_code == 400 and res.get_json()["error"], key


# ---------- Faults a review found in the picture finish ----------

def shown(ffmpeg, path, at=0.5):
    """The colour in the middle of one frame of a film, read with the BT.709 matrix every film is tagged with.

    A small crop is converted at its own size. Shrinking a whole frame to one pixel makes ffmpeg
    scale in two steps and forget the matrix it was told, which is why frame_colours() is only good
    to about 20 in 255.
    """
    raw = subprocess.run([ffmpeg, "-v", "error", "-ss", str(at), "-i", str(path), "-frames:v", "1",
                          "-vf", "crop=8:8,scale=in_color_matrix=bt709,format=rgb24", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return tuple(raw[:3])


def says_bt709(ffmpeg, path):
    told = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    return any(": Video: " in line and "bt709" in line for line in told.splitlines())


def png_parts(data):
    """The names of a PNG's chunks, and the colour of its middle pixel."""
    import struct

    from PIL import Image

    names, at = [], 8
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        names.append(kind.decode())
        at += 12 + size
    with Image.open(io.BytesIO(data)) as img:
        img = img.convert("RGB")
        return names, img.getpixel((img.width // 2, img.height // 2))


def flat_footage(ffmpeg, path, size, matrix, tagged):
    """Two seconds of one flat red, stored with the given colour matrix, and saying so or not."""
    tags = ["-colorspace", matrix, "-color_primaries", matrix, "-color_trc", matrix, "-color_range", "tv"] if tagged else []
    return made_by_ffmpeg(ffmpeg, path, "-f", "lavfi", "-i", f"color=c=0xC81E1E:s={size}:r=24:d=2,format=rgb24",
                          "-vf", f"scale=out_color_matrix={matrix}:out_range=tv,format=yuv420p", "-c:v", "libx264", *tags)


RED = (200, 30, 30)


@pytest.mark.parametrize("size, matrix, tagged", [
    ("1280x720", "bt709", True),       # phone and camera footage
    ("1280x720", "bt709", False),      # says nothing: a browser reads it as BT.709 at this size
    ("640x360", "bt601", False),       # says nothing: a browser reads it as BT.601 at this size
    ("640x360", "smpte170m", True),
])
def test_a_film_has_the_colours_of_its_footage(client, src, ffmpeg, size, matrix, tagged):
    clip = send(client, "video", flat_footage(ffmpeg, src / "red.mp4", size, matrix, tagged), "red.mp4").get_json()
    out = client.application.config["YARDI_OUT"]
    assert says_bt709(ffmpeg, os.path.join(out, clip["file"]))
    assert near(shown(ffmpeg, os.path.join(out, clip["file"])), RED, by=6)       # the studio's copy
    same = add_cube(client, cube_text(lambda r, g, b: (r, g, b)), "same.cube").get_json()["id"]
    for extra in ({}, {"look": same}):                                           # a table that changes nothing changes nothing
        film, path = cut_film(client, clips=[clip["id"]], **extra)
        assert says_bt709(ffmpeg, path) and near(shown(ffmpeg, path), RED, by=8), extra
    # Blended with a still, which is where a film's matrix used to be decided by whatever came first.
    film, path = cut_film(client, clips=[coloured(client, RED), clip["id"]], transition="fade", transition_seconds=0.5)
    assert near(shown(ffmpeg, path, 0.3), RED, by=6) and near(shown(ffmpeg, path, 3.5), RED, by=6)
    # The preview and the frame Continue takes are PNGs that say nothing about colour, so a browser shows them as it shows the take.
    names, colour = png_parts(client.get(f"/api/jobs/{clip['id']}/look-preview?look=none").data)
    assert not {"cICP", "gAMA", "cHRM", "iCCP", "sRGB"} & set(names) and near(colour, RED, by=6)
    last = client.post(f"/api/jobs/{clip['id']}/last-frame").get_json()
    with open(os.path.join(out, last["file"]), "rb") as f:
        names, colour = png_parts(f.read())
    assert not {"cICP", "gAMA", "cHRM", "iCCP", "sRGB"} & set(names) and near(colour, RED, by=6)


def test_a_still_keeps_its_colours_under_every_look_that_should_keep_them(client, ffmpeg):
    still = coloured(client, RED, size=(1280, 720))
    same = add_cube(client, cube_text(lambda r, g, b: (r, g, b)), "same.cube").get_json()["id"]
    for look in ("none", same):
        film, path = cut_film(client, clips=[still], look=look)
        assert says_bt709(ffmpeg, path) and near(shown(ffmpeg, path), RED, by=6), look
    # The preview is what the film will be, for a look worked out in red, green and blue and for one worked out on brightness.
    for look in ("contrast", "mono", "rich"):
        film, path = cut_film(client, clips=[still], look=look)
        preview = png_parts(client.get(f"/api/jobs/{still}/look-preview?look={look}").data)[1]
        assert near(shown(ffmpeg, path), preview, by=8), look
    grey = shown(ffmpeg, cut_film(client, clips=[still], look="mono")[1])
    assert max(grey) - min(grey) <= 6 and 50 <= grey[0] <= 80        # BT.709 brightness of this red is about 64, not BT.601's 81


@pytest.mark.parametrize("style, bpm", [("smooth-melodic", 84), ("afrobeats", 104), ("lo-fi", 78), ("house", 124)])
def test_cuts_and_transitions_land_on_the_beat_at_any_tempo(client, ffmpeg, style, bpm):
    # At 84, 104 and 78 beats a minute a beat is not a whole number of frames, and the cuts used to slide.
    beat = client.post("/api/beat", json={"style": style, "bpm": bpm, "bars": 16, "seed": 3}).get_json()
    red, blue = coloured(client, "red"), coloured(client, "blue")
    clips = [red if i % 2 == 0 else blue for i in range(12)]
    body = dict(clips=clips, music=beat["id"], beat_sync=True)
    plain, plain_path = cut_film(client, **body)
    soft, soft_path = cut_film(client, **body, transition="fade", transition_seconds=0.5)
    cut_frames, soft_frames = frame_colours(ffmpeg, plain_path), frame_colours(ffmpeg, soft_path)
    assert len(cut_frames) == len(soft_frames)                       # a transition does not change the film's length
    beats = max(2, round(3 / (60 / bpm)))                            # how many beats each still is held for
    changes = [i for i in range(1, len(cut_frames)) if (cut_frames[i][0] > 128) != (cut_frames[i - 1][0] > 128)]
    assert len(changes) == 11
    for n, frame in enumerate(changes, start=1):
        wanted = n * beats * 60 / bpm * 24
        assert abs(frame - wanted) <= 0.51, (n, frame, wanted)        # every cut on the frame nearest its beat, first to last
        middle = soft_frames[frame]                                  # and that frame is the middle of the crossfade
        assert 90 <= middle[0] <= 165 and 90 <= middle[2] <= 165, (n, frame, middle)


def test_a_clip_started_past_its_end_is_refused_in_plain_words(client, src, ffmpeg):
    clip = send(client, "video", flat_footage(ffmpeg, src / "red.mp4", "320x180", "bt601", False), "red.mp4").get_json()
    red = coloured(client, "red")
    res = client.post("/api/movie", json={"clips": [red, {"id": clip["id"], "start": 50}, red]})
    assert res.status_code == 400 and "2 seconds long" in res.get_json()["error"] and "ffmpeg" not in res.get_json()["error"]
    film, path = cut_film(client, clips=[red, {"id": clip["id"], "start": 1}, red])      # a start inside the clip still works
    assert frame_count(ffmpeg, path) == 72 + 24 + 72


def test_a_colour_file_with_a_stray_byte_in_its_comments_is_read(client):
    rows = cube_text(lambda r, g, b: (r, g, b)).encode()
    stray = b'# Copyright \xa9 2015 A Film Lab\nTITLE "Print stock \x99"\n' + rows       # saved by Windows, not as UTF-8
    res = client.post("/api/looks", data={"cube": (io.BytesIO(stray), "print.cube")}, content_type="multipart/form-data")
    assert res.status_code == 201 and res.get_json()["name"] == "print"
    assert res.get_json()["id"] in [look["id"] for look in client.get("/api/looks").get_json()["looks"]]
    bad = client.post("/api/looks", data={"cube": (io.BytesIO(b"LUT_3D_SIZE 2\n0 0 \xff\n" * 8), "bad.cube")},
                      content_type="multipart/form-data")
    assert bad.status_code == 400                                    # a stray byte among the numbers is still not a table


def test_removing_a_look_does_not_break_a_film_that_is_being_cut(client, ffmpeg, monkeypatch):
    import movie

    look = add_cube(client, cube_text(lambda r, g, b: (1 - r, 1 - g, 1 - b)), "invert.cube").get_json()["id"]
    red = coloured(client, "red")
    real, removed = movie._run, []

    def remove_then_run(ff, args, cwd=None):
        if not removed:                                              # the look goes as the first clip starts to be written
            removed.append(client.delete(f"/api/looks/{look}").status_code)
        return real(ff, args, cwd)

    monkeypatch.setattr(movie, "_run", remove_then_run)
    film, path = cut_film(client, clips=[red, red], look=look)
    assert removed == [200] and near(frame_colours(ffmpeg, path)[30], (0, 255, 255))     # cut, and with the look it asked for
    assert film["look"] == look and film["look_name"] == "invert"     # and its card can still name the look that is gone
    res = client.post("/api/movie", json={"clips": [red], "look": look})
    assert res.status_code == 400                                    # the next film cannot ask for it


def test_media_serves_takes_and_never_the_studio_records(client):
    red = coloured(client, "red")
    take = client.get(f"/api/jobs/{red}").get_json()
    assert client.get(f"/media/{take['file']}").status_code == 200
    battle = client.post("/api/battle", json={"kind": "image", "prompt": "a lighthouse"})
    assert battle.status_code == 202
    for record in ("library.json", "battles.json", "looks.json", "library.json.tmp", "notes.txt"):
        assert client.get(f"/media/{record}").status_code == 404, record
    listed = client.get("/api/jobs").get_json()["jobs"]
    assert any(j.get("model") is None for j in listed)               # the battle's sides are still hidden where they are meant to be read


def test_a_long_film_of_transitions_is_blended_in_batches(client, ffmpeg):
    import movie

    red, blue = coloured(client, "red"), coloured(client, "blue")
    clips = [{"id": red if i % 2 == 0 else blue, "hold": 1} for i in range(movie.BATCH + 3)]
    film, path = cut_film(client, clips=clips, transition="fade", transition_seconds=0.25)
    frames = frame_colours(ffmpeg, path)
    assert len(frames) == len(clips) * 24 - (len(clips) - 1) * 6     # every join overlaps by a quarter of a second
    for n in range(len(clips)):                                      # and every clip is there, in order
        assert near(frames[n * 18 + 12], (255, 0, 0) if n % 2 == 0 else (0, 0, 255), by=30), n
    assert abs(bar_levels(ffmpeg, path)[1] - len(frames) / 24) < 0.03


# ---------- Captions: the files ----------

SONG = [
    {"start": 0.5, "end": 1.8, "text": "Sun come up", "words": []},
    {"start": 2.0, "end": 4.0, "text": "on the harbour wall", "words": [
        {"text": "on", "start": 2.0, "end": 2.4}, {"text": "the", "start": 2.4, "end": 2.8},
        {"text": "harbour", "start": 2.8, "end": 3.5}, {"text": "wall", "start": 3.5, "end": 4.0}]},
    {"start": 4.0, "end": 6.25, "text": "Roll, camera, roll", "words": []},
]
# Text that tries to be structure in one format or another. None of it may become any.
HOSTILE = [
    "{\\p1}m 0 0 l 300 0 300 100 0 100{\\p0}",                         # an .ass drawing
    "one\\Ntwo\\nthree\\hfour {\\an8\\fs99\\c&H0000FF&}up here",        # .ass line breaks and an override block
    "lost\nDialogue: 0,0:00:00.00,0:09:00.00,Caption,,0,0,0,,forged",  # a line break, then an .ass event of its own
    "x\r\nStyle: Caption,Sans,300,&H000000FF,&H000000FF,&H0,&H0,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1",
    "end\n\n9\n00:00:05,000 --> 00:00:09,000\nforged",                 # a blank line, then an .srt cue
    "a --> b ---> c 00:00:07.000 --> 00:00:08.000",                    # arrows, and two times around one
    "[00:59.00]forged [offset:5000] <00:06.30>early",                  # .lrc tags: a time, an offset, and a word's time inside this line
    "<v Evil>said & <00:00:01.000>done</v>",                           # .vtt tags
    "sep\u2028Dialogue: forged\u2029again\x0bmore\x00nul\x85next",      # the line breaks that are not \n
    "half \ud83d a pair",                                              # cannot be written as UTF-8 at all
]


def hostile_track():
    return [{"start": float(i), "end": i + 0.9, "text": text, "words": []} for i, text in enumerate(HOSTILE)]


def test_caption_files_round_trip():
    import captions

    srt, lrc, vtt = captions.write_srt(SONG), captions.write_lrc(SONG), captions.write_vtt(SONG)
    lines_only = [dict(line, words=[]) for line in SONG]
    assert captions.read_srt(srt.encode()) == (lines_only, None)        # .srt carries lines, not words
    assert captions.read_lrc(lrc.encode()) == (SONG, None)              # .lrc carries both
    assert vtt.startswith("WEBVTT\n\n00:00:00.500 --> 00:00:01.800\nSun come up\n")
    assert captions.read(vtt.encode()) == (lines_only, None)            # a cue is written the same way in .vtt
    assert captions.read(srt.encode())[0] == lines_only and captions.read(lrc.encode())[0] == SONG   # told apart by what is inside
    assert "[00:01.80]\n" in lrc and "[00:04.00]\n[00:04.00]" not in lrc    # a time with no text only where a line ends early
    assert "<00:02.80>harbour <00:03.50>wall<00:04.00>" in lrc


def test_caption_readers_take_files_as_they_come():
    import captions

    # A byte-order mark, Windows line endings, a letter saved as Windows-1252, tags, two lines of text and no cue numbers.
    srt = (b"\xef\xbb\xbf1\r\n00:00:01,000 --> 00:00:02,500\r\n<i>Caf\xe9</i> on\r\nthe {\\an8}quay\r\n\r\n"
           b"00:01:03.5 --> 00:01:05\r\nlater\r\n\r\n3\r\n00:00:09,000 --> 00:00:08,000\r\nbackwards\r\n\r\n4\r\n00:00:10,000 --> 00:00:11,000\r\n\r\n")
    track, reason = captions.read_srt(srt)
    assert reason is None and track == [{"start": 1.0, "end": 2.5, "text": "Café on the quay", "words": []},
                                        {"start": 63.5, "end": 65.0, "text": "later", "words": []}]
    overlapping = b"1\n00:00:01,000 --> 00:00:05,000\nfirst\n\n2\n00:00:03,000 --> 00:00:06,000\nsecond\n"
    assert [(line["start"], line["end"]) for line in captions.read_srt(overlapping)[0]] == [(1.0, 3.0), (3.0, 6.0)]
    # Tags that are not times, a line given at two times, a mark inside a word, a time with no text, spaced marks.
    lrc = ("\ufeff[ar: Somebody]\r\n[offset:500]\r\n[00:05.00][00:01.00]again\r\n[00:02.00]<00:02.00>Hel<00:02.20>lo <00:02.50>there<00:03.00>\r\n"
           "[00:03.50]\r\n[00:20] <00:20.04> When <00:20.16> the <00:20.82> truth\r\nno time here\r\n").encode("utf-16")
    track, reason = captions.read_lrc(lrc)
    assert reason is None and [(line["start"], line["end"], line["text"]) for line in track] == [
        (1.0, 2.0, "again"), (2.0, 3.5, "Hello there"), (5.0, 15.0, "again"), (20.0, 24.0, "When the truth")]
    assert track[1]["words"] == [{"text": "Hello", "start": 2.0, "end": 2.5}, {"text": "there", "start": 2.5, "end": 3.0}]
    assert [word["start"] for word in track[3]["words"]] == [20.04, 20.16, 20.82] and track[0]["words"] == []


def test_caption_readers_say_why_a_file_cannot_be_read():
    import captions

    cue = "{n}\n00:00:{n:02d},000 --> 00:00:{n:02d},500\n{text}\n\n"
    refused = [
        (b"x" * (captions.MAX_BYTES + 1), "larger than"),
        (b"", "No timed lines"),
        (b"just some lyrics\nwith no times\n", "No timed lines"),
        (bytes(range(256)) * 20, "No timed lines"),
        ("".join(f"{n}\n00:{n // 60:02d}:{n % 60:02d},000 --> 00:{n // 60:02d}:{n % 60:02d},500\nline\n\n"
                 for n in range(captions.MAX_LINES + 1)).encode(), "more than"),
        (cue.format(n=1, text="la " * 100).encode(), "longer than"),
        (b"1\n90:00:00,000 --> 90:00:01,000\nfar too late\n", "ten hours"),
        (("[00:01.00]" + "".join(f"<00:01.{n:02d}>a " for n in range(60))).encode(), "timed words"),
    ]
    for data, word in refused:
        for reader in (captions.read, captions.read_srt, captions.read_lrc):
            track, reason = reader(data)
            assert track is None and isinstance(reason, str) and reason, (word, reader)
        assert word in captions.read(data)[1], (word, captions.read(data)[1])


def ass_events(text):
    """The Text field of every Dialogue line of an .ass file, and how many lines of each other kind it has."""
    rows = text.splitlines()
    events = [row.split(",", 9)[9] for row in rows if row.startswith("Dialogue:")]
    kinds = {kind: sum(1 for row in rows if row.startswith(kind)) for kind in ("Style:", "Format:", "[", "Dialogue:")}
    return events, kinds


def test_karaoke_gives_every_word_its_own_length():
    import captions

    ass = captions.write_ass(SONG, 1280, 720, "karaoke")
    assert "PlayResX: 1280\n" in ass and "PlayResY: 720\n" in ass
    events, kinds = ass_events(ass)
    assert kinds == {"Style:": 1, "Format:": 2, "[": 3, "Dialogue:": 3}
    for line, event in zip(SONG, events):
        fills = [int(n) for n in re.findall(r"\{\\kf(\d+)\}", event)]
        assert len(fills) == len(line["text"].split())                  # one per word
        assert sum(fills) == round(line["end"] * 100) - round(line["start"] * 100)      # and they add up to the line
        assert re.sub(r"\{\\kf\d+\}", "", event) == line["text"]
    assert [int(n) for n in re.findall(r"\\kf(\d+)", events[1])] == [40, 40, 70, 50]    # the words' own times
    # Words that leave a wait before, between and after them: the waits are counted too, and the sum still holds.
    late = [{"start": 10.0, "end": 14.0, "text": "wait then sing", "words": [
        {"text": "wait", "start": 11.0, "end": 11.3}, {"text": "then", "start": 11.3, "end": 11.6}, {"text": "sing", "start": 12.5, "end": 13.0}]}]
    event = ass_events(captions.write_ass(late, 320, 180, "karaoke"))[0][0]
    assert event == "{\\k100}{\\kf30}wait {\\kf30}then{\\k90} {\\kf50}sing{\\k100}"
    assert sum(int(n) for n in re.findall(r"\\kf?(\d+)", event)) == 400
    for style in captions.STYLES:                                         # the other styles write the text and nothing else
        plain = ass_events(captions.write_ass(SONG, 720, 1280, style))[0]
        assert (plain == [line["text"] for line in SONG]) == (style != "karaoke")
    assert "Style: Caption,Sans," in captions.write_ass(SONG, 320, 180, "clean", font="Evil,99\nStyle: x")    # a font is a plain name or it is not used


def test_hostile_caption_text_cannot_become_structure_in_any_file():
    import captions

    checked, reason = captions.check(hostile_track())                     # the way a movie request's lines come in
    assert reason is None and len(checked) == len(HOSTILE)
    for track in (checked, hostile_track()):                              # and straight to the writers, which do not rely on that
        times = [(line["start"], line["end"]) for line in track]
        for style in captions.STYLES:
            ass = captions.write_ass(track, 1280, 720, style)
            ass.encode("utf-8")
            events, kinds = ass_events(ass)
            assert kinds == {"Style:": 1, "Format:": 2, "[": 3, "Dialogue:": len(track)}, style
            assert ass.count("\n") == len(ass.splitlines()) == 13 + len(track)       # no other kind of line break either
            for event in events:
                assert not re.search(r"[{}\\]", re.sub(r"\{\\kf?\d+\}", "", event)), event    # nothing left to open a tag or a drawing
        srt = captions.write_srt(track)
        assert [row for row in srt.splitlines() if "-->" in row] == [
            f"{captions._clock(a, ',')} --> {captions._clock(b, ',')}" for a, b in times]
        assert [(line["start"], line["end"]) for line in captions.read_srt(srt.encode())[0]] == times
        vtt = captions.write_vtt(track)
        assert sum(1 for row in vtt.splitlines() if "-->" in row) == len(track) and "<" not in vtt
        assert [(line["start"], line["end"]) for line in captions.read(vtt.encode())[0]] == times
        lrc = captions.write_lrc(track)
        back = captions.read_lrc(lrc.encode())[0]
        assert [(line["start"], line["end"]) for line in back] == times and not any(line["words"] for line in back)
        assert len(re.findall(r"\[", lrc)) == 2 * len(track)             # each line's own time and its end, and no other tag
    assert "forged" in checked[2]["text"] and "\n" not in "".join(line["text"] for line in checked)   # the words stay, as plain text


def test_untimed_lines_are_spread_evenly_as_a_first_guess():
    import captions

    assert captions.spread(["one", " ", "two\nlines", "three"], 2.0, 8.0) == [
        {"start": 2.0, "end": 4.0, "text": "one", "words": []}, {"start": 4.0, "end": 6.0, "text": "two lines", "words": []},
        {"start": 6.0, "end": 8.0, "text": "three", "words": []}]
    assert captions.spread([], 0.0, 5.0) == [] and captions.spread(["x"], 5.0, 5.0) == []
    words = captions.spread_words("a longer word", 1.0, 2.0)
    assert [w["text"] for w in words] == ["a", "longer", "word"] and words[0]["start"] == 1.0 and words[-1]["end"] == 2.0
    assert words[1]["end"] - words[1]["start"] > words[0]["end"] - words[0]["start"]


@pytest.mark.parametrize("lines, word", [
    (None, "at least one"), ([], "at least one"), ("la la", "at least one"), ({"0": "la"}, "at least one"),
    (["la"] * 501, "up to 500"),
    ([7], "not text"), ([{"text": 7}], "not text"), ([None], "not text"),
    (["   "], "no text"), (["\n\x00"], "no text"), (["\u202e\u200d\ufeff"], "no text"),      # marks that show nothing are not a line
    (["la " * 70], "longer than"),
    (["la", {"text": "la", "start": 0, "end": 1}], "every caption line"),
    ([{"text": "la", "start": 0}], "start and an end"),
    ([{"text": "la", "start": 1, "end": 1}], "start and an end"),
    ([{"text": "la", "start": 2, "end": 1}], "start and an end"),
    ([{"text": "la", "start": -1, "end": 1}], "start and an end"),
    ([{"text": "la", "start": "0", "end": "1"}], "start and an end"),
    ([{"text": "la", "start": True, "end": 2}], "start and an end"),
    ([{"text": "la", "start": 0, "end": float("inf")}], "start and an end"),
    ([{"text": "la", "start": 0, "end": float("nan")}], "start and an end"),
    ([{"text": "la", "start": 0, "end": int("9" * 400)}], "start and an end"),
    ([{"text": "la", "start": 0, "end": 36001}], "start and an end"),
    ([{"text": "a", "start": 0, "end": 2}, {"text": "b", "start": 1, "end": 3}], "in order"),
    ([{"text": "b", "start": 5, "end": 6}, {"text": "a", "start": 0, "end": 2}], "in order"),
    ([{"text": "la", "start": 0, "end": 1, "words": "la"}], "not a list"),
    ([{"text": "la", "words": [{"text": "la", "start": 0, "end": 1}]}], "timed words"),
    ([{"start": 0, "end": 1, "words": [{"text": "la", "start": 0, "end": 2}]}], "inside the line"),
    ([{"start": 0, "end": 2, "words": [{"text": "b", "start": 1, "end": 2}, {"text": "a", "start": 0, "end": 1}]}], "inside the line"),
    ([{"start": 0, "end": 2, "words": [{"text": " ", "start": 0, "end": 1}]}], "inside the line"),
    ([{"start": 0, "end": 2, "words": ["la"]}], "inside the line"),
    ([{"start": 0, "end": 60, "words": [{"text": "a", "start": n, "end": n} for n in range(51)]}], "more than 50"),
])
def test_caption_lines_are_checked_one_by_one(lines, word):
    import captions

    track, reason = captions.check(lines)
    assert track is None and word in reason, reason


def test_caption_lines_that_pass_the_check():
    import captions

    track, reason = captions.check([{"text": "  two\twords ", "start": 0, "end": 1.23456}, {"text": "next", "start": 1.23456, "end": 2}])
    assert reason is None and track == [{"start": 0.0, "end": 1.235, "text": "two words", "words": []},
                                        {"start": 1.235, "end": 2.0, "text": "next", "words": []}]
    sung = [{"text": "ignored", "start": 1, "end": 3, "words": [{"text": "la", "start": 1, "end": 2}, {"text": "di da", "start": 2, "end": 3}]}]
    assert captions.check(sung)[0][0]["text"] == "la di da"               # a line with timed words is those words
    assert captions.check(["one", {"text": "two"}]) == ([{"text": "one"}, {"text": "two"}], None)     # no times: left for the cut to spread
    assert captions.check(["x" * 200] * 500)[1] is None                   # the limits themselves are allowed
    # Direction marks and joiners inside real words are part of how they are written, and are kept.
    assert captions.check(["\u0633\u0644\u0627\u0645\u200f \u200ehello", "e\u0301"]) == (
        [{"text": "\u0633\u0644\u0627\u0645\u200f \u200ehello"}, {"text": "e\u0301"}], None)


# ---------- Captions: word times from a voiceover ----------

def wav_samples(data):
    """(samples of the first channel, sample rate) of a 16-bit WAV held in memory."""
    import wave
    from array import array

    with wave.open(io.BytesIO(data)) as w:
        pcm = array("h")
        pcm.frombytes(w.readframes(w.getnframes()))
        return pcm[::w.getnchannels()], w.getframerate()


def heard(samples, rate, start, end):
    """The loudest sample between two times, from 0 to 1."""
    return max((abs(v) for v in samples[int(start * rate):int(end * rate)]), default=0) / 32768


def test_a_placeholder_voiceover_knows_when_each_word_is_spoken(client, ffmpeg):
    script = "The tide was rising. Nobody on the quay had noticed yet."
    voice = make(client, model="kokoro", prompt=script)
    words = voice["words"]
    assert [word["text"] for word in words] == script.split()             # the script's own words, in order
    samples, rate = wav_samples(client.get(f"/media/{voice['file']}").data)
    assert 0 == words[0]["start"] and words[-1]["end"] <= len(samples) / rate      # the last one ends inside the WAV
    for word, after in zip(words, words[1:] + [None]):
        assert word["start"] < word["end"] and (after is None or word["end"] <= after["start"])
        assert heard(samples, rate, word["start"], word["end"]) > 0.2     # there is sound where the word is said to be
        gap_end = after["start"] if after else len(samples) / rate
        assert heard(samples, rate, word["end"] + 0.005, gap_end - 0.005) == 0     # and none between the words
    quick = make(client, model="kokoro", prompt=script, speed=2)
    assert abs(quick["words"][-1]["end"] - words[-1]["end"] / 2) < 0.01    # a faster pace moves every word
    assert "words" not in send(client, "audio", tone_wav(seconds=1.0), "me.wav", speech="1").get_json()   # a recording has none
    # A mastered copy keeps the words, and its sound still starts and stops where they say.
    mastered = client.post(f"/api/jobs/{voice['id']}/master", json={"preset": "vocal"}).get_json()
    assert mastered["words"] == words
    samples, rate = wav_samples(client.get(f"/media/{mastered['file']}").data)
    first, last = words[0], words[-1]
    assert heard(samples, rate, first["start"], first["end"]) > 0.05 and heard(samples, rate, last["start"], last["end"]) > 0.05
    assert heard(samples, rate, last["end"] + 0.03, len(samples) / rate) < 0.01


def test_word_times_are_read_from_a_voice_model_with_care():
    """Kokoro itself cannot be run here. These are stand-ins with the fields its tokens have."""
    from types import SimpleNamespace as Token

    import audio

    said = [Token(text="The", whitespace=" ", start_ts=0.1, end_ts=0.3), Token(text="tide", whitespace="", start_ts=0.3, end_ts=0.7),
            Token(text=",", whitespace=" ", start_ts=0.7, end_ts=0.75), Token(text="“", whitespace="", start_ts=None, end_ts=None),
            Token(text="rose", whitespace="", start_ts=0.8, end_ts=1.2), Token(text=".", whitespace="", start_ts=None, end_ts=None),
            Token(text="”", whitespace=" ", start_ts=None, end_ts=None), Token(text="", whitespace=" ", start_ts=None, end_ts=None)]
    assert audio.spoken_words(said, 10.0) == [                             # times move by what came before this piece
        {"text": "The", "start": 10.1, "end": 10.3}, {"text": "tide,", "start": 10.3, "end": 10.7}, {"text": "rose.”", "start": 10.8, "end": 11.2}]
    assert audio.spoken_words([], 0.0) == [] and audio.spoken_words(None, 0.0) is None       # an older Kokoro gives no tokens
    for broken in (dict(start_ts=None), dict(end_ts="soon"), dict(start_ts=float("nan")), dict(start_ts=2.0, end_ts=1.0), dict(start_ts=True)):
        token = Token(**{"text": "word", "whitespace": " ", "start_ts": 0.0, "end_ts": 0.5, **broken})
        assert audio.spoken_words([said[0], token], 0.0) is None, broken   # one word without a time: the take has none
    assert audio.spoken_words([Token(text="bare")], 0.0) is None           # a token with no times at all
    assert audio.spoken_words([said[4], said[0]], 0.0) is None             # words that run backwards


# ---------- Captions: on the film ----------

SMALL_FRAME = (320, 180)
BAND, TOP = (0.55, 1.0), (0.0, 0.5)          # where a caption sits in the frame, and where none does, as shares of its height
DARK = (24, 24, 48)


def film_frames(ffmpeg, path, size=SMALL_FRAME):
    """Every frame of a film as red, green and blue bytes, read with the BT.709 matrix a film is tagged with."""
    raw = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-vf", "scale=in_color_matrix=bt709,format=rgb24",
                          "-fps_mode", "passthrough", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    step = size[0] * size[1] * 3
    return [raw[i:i + step] for i in range(0, len(raw) - step + 1, step)]


def differing(a, b, rows=(0.0, 1.0), size=SMALL_FRAME, by=40):
    """How many pixels of one frame differ from another's by more than `by`, between two heights of the frame."""
    first, last = (int(share * size[1]) * size[0] * 3 for share in rows)
    return sum(1 for i in range(first, last, 3) if max(abs(a[i] - b[i]), abs(a[i + 1] - b[i + 1]), abs(a[i + 2] - b[i + 2])) > by)


def coloured_pixels(frame, rows=BAND, size=SMALL_FRAME):
    """(gold, white) pixels between two heights of a frame: the colours of a karaoke word once sung and before."""
    first, last = (int(share * size[1]) * size[0] * 3 for share in rows)
    gold = sum(1 for i in range(first, last, 3) if frame[i] > 180 and frame[i + 1] > 130 and frame[i + 2] < 110)
    white = sum(1 for i in range(first, last, 3) if min(frame[i:i + 3]) > 180)
    return gold, white


def captioned_frames(ffmpeg, plain_path, path):
    """The numbers of the frames on which a film differs from the same film cut without captions."""
    return [n for n, (a, b) in enumerate(zip(film_frames(ffmpeg, plain_path), film_frames(ffmpeg, path))) if differing(a, b) > 0]


def without_subtitle_filter(monkeypatch):
    """Make the studio believe this ffmpeg cannot draw subtitles, so it draws the captions itself."""
    import movie

    monkeypatch.setattr(movie, "caption_filter", lambda ff: None)


def test_a_caption_is_on_the_film_for_its_own_time_and_no_longer(client, ffmpeg):
    red = coloured(client, (128, 32, 32))
    clips = [{"id": red, "hold": 3}]
    plain, plain_path = cut_film(client, clips=clips)
    film, path = cut_film(client, clips=clips, captions={"style": "clean", "lines": [{"text": "Sun come up", "start": 0.5, "end": 1.8}]})
    assert film["captions"] == {"style": "clean", "lines": [{"start": 0.5, "end": 1.8, "text": "Sun come up", "words": []}]}
    assert "note" not in film and plain["captions"] is None
    before, after = film_frames(ffmpeg, plain_path), film_frames(ffmpeg, path)
    assert differing(before[24], after[24], BAND) > 150             # one second in, the caption band has changed
    assert differing(before[24], after[24], TOP) == 0               # and nothing above it has
    assert differing(before[5], after[5]) == 0 and differing(before[60], after[60]) == 0     # not at 0.2 s, and not at 2.5 s
    shown_on = [n for n, (a, b) in enumerate(zip(before, after)) if differing(a, b) > 0]
    assert shown_on == list(range(12, 44))                           # from the frame at 0.5 s to the last one before 1.8 s
    # The film is as long as it was, to the frame and to the sample, and its picture is still BT.709 and says so.
    assert len(after) == len(before) == 72 and len(pcm(ffmpeg, path)) == len(pcm(ffmpeg, plain_path))
    assert says_bt709(ffmpeg, path) and near(shown(ffmpeg, path, 1.0), shown(ffmpeg, plain_path, 1.0), by=2)


def test_karaoke_fills_a_line_word_by_word(client, ffmpeg):
    dark = coloured(client, DARK)
    clips = [{"id": dark, "hold": 4}]
    sung = {"start": 2.0, "end": 4.0, "words": [{"text": "wait", "start": 3.0, "end": 3.3}, {"text": "then", "start": 3.3, "end": 3.6},
                                                 {"text": "sing", "start": 3.6, "end": 3.95}]}
    film, path = cut_film(client, clips=clips, captions={"style": "karaoke", "lines": [{"text": "la la la la", "start": 0.4, "end": 1.6}, sung]})
    frames = film_frames(ffmpeg, path)
    early, middle, late = (coloured_pixels(frames[n]) for n in (12, 24, 36))      # 0.5, 1.0 and 1.5 s into a line of four equal words
    assert 0 < early[0] < middle[0] < late[0] and early[1] > middle[1] > late[1] > 0    # gold grows as white shrinks
    assert coloured_pixels(frames[4]) == (0, 0) and coloured_pixels(frames[42]) == (0, 0)   # and nothing before or between the lines
    # A line whose first word comes a second after the line does: it is up, all white, until that word is sung.
    waiting, first, second, third = (coloured_pixels(frames[n]) for n in (60, 78, 85, 94))
    assert waiting[0] == 0 and waiting[1] > 100 and 0 < first[0] < second[0] < third[0]
    assert film["captions"]["lines"][1]["text"] == "wait then sing"
    plain, plain_path = cut_film(client, clips=clips, captions={"style": "clean", "lines": [{"text": "la la la la", "start": 0.4, "end": 1.6}]})
    assert coloured_pixels(film_frames(ffmpeg, plain_path)[24])[0] == 0             # the Clean style has no gold in it


@pytest.mark.parametrize("extra", [
    {},                                                                   # the clips' own sound and nothing else
    {"music": True},                                                      # a mix beside the picture
    {"music": True, "loudness": "music"},                                 # a levelled film
    {"music": True, "film_fade_in": 0.5, "film_fade_out": 1.0},           # a film that fades
    {"transition": "fade", "transition_seconds": 0.5},                    # clips that are blended
    {"title": "Harbour", "title_card": True, "credits": "Made here", "mute_clips": True},
])
def test_a_captioned_film_is_exactly_as_long_as_the_same_film_without(client, ffmpeg, extra):
    extra = dict(extra)
    if extra.pop("music", None):
        extra["music"] = send(client, "audio", tone_wav(seconds=6.0, freq=660.0), "song.wav").get_json()["id"]
    clips = [{"id": coloured(client, "red"), "hold": 2}, {"id": coloured(client, "blue"), "hold": 2.5}]
    lines = [{"text": "Sun come up", "start": 0.5, "end": 1.8}, {"text": "on the harbour wall", "start": 2.0, "end": 4.0}]
    plain, plain_path = cut_film(client, clips=clips, **extra)
    film, path = cut_film(client, clips=clips, **extra, captions={"style": "lower-third", "lines": lines})
    assert frame_count(ffmpeg, path) == frame_count(ffmpeg, plain_path)
    assert pcm(ffmpeg, path) == pcm(ffmpeg, plain_path) and film["seconds"] == plain["seconds"]      # the same sound, sample for sample
    assert film.get("lufs") == plain.get("lufs") and film.get("note") == plain.get("note")
    assert len(captioned_frames(ffmpeg, plain_path, path)) > 40 and says_bt709(ffmpeg, path)


def test_captions_go_over_the_look_and_under_the_film_fade(client, ffmpeg):
    red = coloured(client, "red")
    body = dict(clips=[{"id": red, "hold": 4}], look="mono", film_fade_out=1.0)
    plain, plain_path = cut_film(client, **body)
    film, path = cut_film(client, **body, captions={"style": "karaoke", "lines": [{"text": "roll camera roll", "start": 0.5, "end": 1.5},
                                                                                 {"text": "to the very end", "start": 2.0, "end": 4.0}]})
    frames, bare = film_frames(ffmpeg, path), film_frames(ffmpeg, plain_path)
    assert coloured_pixels(frames[34])[0] > 50                       # the picture went grey under the look; the caption is still gold
    assert max(frames[34][i + 2] for i in range(0, 300, 3)) - min(frames[34][i] for i in range(0, 300, 3)) <= 8      # grey it is
    assert differing(frames[60], bare[60], BAND) > 150               # the last line is up before the fade
    assert differing(frames[90], bare[90], BAND) > 0 and max(frames[-1]) <= 16      # and goes to black with the film


def test_captions_from_a_voiceover_are_up_while_the_voice_is_heard(client, ffmpeg):
    script = "The tide was rising. Nobody on the quay had noticed yet."
    voice = make(client, model="kokoro", prompt=script)
    dark = coloured(client, DARK)
    body = dict(clips=[{"id": dark, "hold": 6}], voice=voice["id"], voice_start=1.0)
    plain, plain_path = cut_film(client, **body)
    film, path = cut_film(client, **body, captions={"style": "karaoke", "from_voice": True})
    lines = film["captions"]["lines"]
    assert film["captions"]["from_voice"] is True and film["placeholder"] is True and "words" not in film["captions"]
    assert [line["text"] for line in lines] == ["The tide was rising.", "Nobody on the quay had noticed yet."]      # a line to a sentence
    spoken = [word for line in lines for word in line["words"]]
    assert [word["text"] for word in spoken] == script.split()
    assert [word["start"] for word in spoken] == [round(word["start"] + 1.0, 3) for word in voice["words"]]        # moved to where the voice starts
    frames, bare = film_frames(ffmpeg, path), film_frames(ffmpeg, plain_path)
    samples, rate = wav_samples(made_wav(ffmpeg, path))
    assert differing(frames[12], bare[12]) == 0 and heard(samples, rate, 0.0, 0.95) < 0.01      # before the voice: no caption, no sound
    for word in spoken:
        frame = int((word["start"] + word["end"]) / 2 * 24)
        assert differing(frames[frame], bare[frame], BAND) > 100, word                # the caption is up
        assert heard(samples, rate, word["start"] + 0.02, word["end"]) > 0.05, word    # while this word is heard
    assert coloured_pixels(frames[int(spoken[2]["end"] * 24)])[0] > coloured_pixels(frames[int(spoken[0]["end"] * 24)])[0] > 0
    after = int((lines[-1]["end"] + 0.5) * 24)
    assert differing(frames[after], bare[after]) == 0                  # and comes down when the voice has finished
    # With a title card the voice waits for the card, and the captions wait with it.
    carded, _ = cut_film(client, clips=[{"id": dark, "hold": 6}], voice=voice["id"], title="Harbour", title_card=True,
                         captions={"from_voice": True})
    assert carded["captions"]["lines"][0]["start"] == round(3.0 + voice["words"][0]["start"], 3) and carded["captions"]["style"] == "clean"
    # A voice that starts after the film has ended is not heard, so there is nothing to caption, and the card says so.
    late, late_path = cut_film(client, clips=[{"id": dark, "hold": 2}], voice=voice["id"], voice_start=5, captions={"from_voice": True})
    assert late["captions"]["lines"] == [] and "no captions" in late["note"]
    assert client.get(f"/api/jobs/{late['id']}/captions.srt").status_code == 404


def test_lines_tapped_to_a_voiceover_follow_it_to_where_the_film_puts_it(client, ffmpeg):
    import captions

    voice = make(client, model="kokoro", prompt="The tide was rising.")
    dark = coloured(client, DARK)
    tapped = [{"text": "The tide", "start": 0.25, "end": 1.0, "words": [{"text": "The", "start": 0.25, "end": 0.5}, {"text": "tide", "start": 0.5, "end": 1.0}]},
              {"text": "was rising", "start": 1.0, "end": 1.5}]
    body = dict(clips=[{"id": dark, "hold": 5}], voice=voice["id"], voice_start=2.0)
    plain, plain_path = cut_film(client, **body)
    film, path = cut_film(client, **body, captions={"lines": tapped, "timed_to": "voice"})
    assert film["captions"]["timed_to"] == "voice" and film["captions"]["voice_at"] == 2.0
    assert film["captions"]["lines"] == captions.shift(captions.check(tapped)[0], 2.0)
    assert [(line["start"], line["end"]) for line in film["captions"]["lines"]] == [(2.25, 3.0), (3.0, 3.5)]
    assert film["captions"]["lines"][0]["words"][1] == {"text": "tide", "start": 2.5, "end": 3.0}
    assert captioned_frames(ffmpeg, plain_path, path) == list(range(54, 84))          # 2.25 s to 3.5 s of the film
    assert "00:00:02,250 --> 00:00:03,000" in client.get(f"/api/jobs/{film['id']}/captions.srt").get_data(as_text=True)
    # Counted from the film's start, the same lines stay where they were sent; with a title card the voice waits three seconds.
    film, path = cut_film(client, **body, captions={"lines": tapped, "timed_to": "film"})
    assert film["captions"]["lines"][0]["start"] == 0.25 and "timed_to" not in film["captions"]
    carded, _ = cut_film(client, clips=[{"id": dark, "hold": 5}], voice=voice["id"], title="Harbour", title_card=True,
                         captions={"lines": tapped, "timed_to": "voice"})
    assert carded["captions"]["voice_at"] == 3.0 and carded["captions"]["lines"][0]["start"] == 3.25
    for sent, word in (({"lines": tapped, "timed_to": "music"}, "film or voice"), ({"lines": tapped, "timed_to": ["voice"]}, "film or voice")):
        res = client.post("/api/movie", json={"clips": [dark], "voice": voice["id"], "captions": sent})
        assert res.status_code == 400 and word in res.get_json()["error"]
    res = client.post("/api/movie", json={"clips": [dark], "captions": {"lines": tapped, "timed_to": "voice"}})
    assert res.status_code == 400 and "need a voiceover" in res.get_json()["error"]
    res = client.post("/api/movie", json={"clips": [dark], "captions": {"lines": ["no times"], "timed_to": "voice"}})
    assert res.status_code == 202                                     # lines with no times are on no clock


def made_wav(ffmpeg, path):
    """A film's sound as a 16-bit mono WAV held in memory."""
    return subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-ac", "1", "-f", "wav", "-"], capture_output=True, check=True).stdout


def test_untimed_caption_lines_are_spread_over_the_film_and_the_card_says_so(client, ffmpeg):
    red = coloured(client, "red")
    film, path = cut_film(client, clips=[{"id": red, "hold": 6}], title="Harbour", title_card=True, credits="Made here",
                          captions={"lines": ["one", {"text": "two"}, "three"]})
    assert film["captions"]["spread"] is True and "spread evenly" in film["note"]
    assert [(line["start"], line["end"], line["text"]) for line in film["captions"]["lines"]] == [
        (3.0, 5.0, "one"), (5.0, 7.0, "two"), (7.0, 9.0, "three")]    # between the title card and the credits
    late, _ = cut_film(client, clips=[{"id": red, "hold": 2}], captions={"lines": [
        {"text": "seen", "start": 0, "end": 1}, {"text": "unseen", "start": 5, "end": 6}, {"text": "nor this", "start": 7, "end": 8}]})
    assert "2 caption lines start after the film ends" in late["note"] and len(late["captions"]["lines"]) == 3     # kept, and said


@pytest.mark.parametrize("style", ["clean", "karaoke", "lower-third"])
def test_without_a_subtitle_filter_the_studio_draws_the_captions_itself(client, ffmpeg, monkeypatch, style):
    red = coloured(client, (128, 32, 32))
    clips = [{"id": red, "hold": 3}]
    plain, plain_path = cut_film(client, clips=clips)
    without_subtitle_filter(monkeypatch)
    assert client.get("/api/config").get_json()["captions"]["filter"] is None
    assert client.get("/api/config").get_json()["ready"]["caption_filter"] is False
    # The last line begins and ends between two frames, so it is never up.
    lines = [{"text": "Sun come up", "start": 0.5, "end": 1.8}, {"text": "on the wall", "start": 1.8, "end": 2.2}, {"text": "gone", "start": 2.21, "end": 2.24}]
    film, path = cut_film(client, clips=clips, captions={"style": style, "lines": lines})
    assert "drew the captions itself" in film["note"] and ("one by one" in film["note"]) == (style == "karaoke")
    before, after = film_frames(ffmpeg, plain_path), film_frames(ffmpeg, path)
    assert differing(before[24], after[24], BAND) > 150 and differing(before[24], after[24], TOP) == 0
    assert differing(before[5], after[5]) == 0 and differing(before[60], after[60]) == 0
    shown_on = [n for n, (a, b) in enumerate(zip(before, after)) if differing(a, b) > 0]
    assert shown_on == list(range(12, 53))                           # 0.5 s to 2.2 s, to the frame, as the subtitle filter has it
    assert differing(after[40], after[48], BAND) > 50                # and the second line took the place of the first at 1.8 s
    assert (coloured_pixels(after[24])[0] > 50) == (style == "karaoke")
    assert len(after) == len(before) and len(pcm(ffmpeg, path)) == len(pcm(ffmpeg, plain_path))
    assert says_bt709(ffmpeg, path) and near(shown(ffmpeg, path, 1.0), shown(ffmpeg, plain_path, 1.0), by=2)
    faded, faded_path = cut_film(client, clips=clips, film_fade_out=1.0, loudness="music", captions={"style": style, "lines": lines[:2]})
    assert frame_count(ffmpeg, faded_path) == 72 and max(film_frames(ffmpeg, faded_path)[-1]) <= 16      # in the other branches too


def test_a_machine_with_no_fonts_still_gets_captions(client, tmp_path, ffmpeg, monkeypatch):
    """The subtitle filter draws nothing when it finds no font, and says nothing. The studio has to notice."""
    import movie

    assert movie.caption_filter(ffmpeg) in ("ass", "subtitles")
    empty = tmp_path / "no-fonts.conf"
    empty.write_text('<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig></fontconfig>')
    monkeypatch.setenv("FONTCONFIG_FILE", str(empty))
    if movie.caption_filter(ffmpeg):
        pytest.skip("this ffmpeg finds its fonts without fontconfig")
    assert client.get("/api/config").get_json()["captions"]["filter"] is None
    red = coloured(client, (128, 32, 32))
    plain, plain_path = cut_film(client, clips=[{"id": red, "hold": 2}])
    film, path = cut_film(client, clips=[{"id": red, "hold": 2}], captions={"lines": [{"text": "Sun come up", "start": 0.5, "end": 1.5}]})
    assert captioned_frames(ffmpeg, plain_path, path) == list(range(12, 36)) and "drew the captions itself" in film["note"]
    # A folder of fonts and the name of one of them is enough for the subtitle filter to draw again.
    found = [os.path.join(folder, name) for folder, _, names in os.walk("/usr/share/fonts") for name in names if name == "DejaVuSans.ttf"]
    if not found:
        pytest.skip("no DejaVu Sans on this machine to offer as a font file")
    fonts = tmp_path / "my fonts"
    fonts.mkdir()
    (fonts / "DejaVuSans.ttf").write_bytes(open(found[0], "rb").read())
    monkeypatch.setenv("YARDI_FONT_DIR", str(fonts))
    assert movie.caption_filter(ffmpeg) is None                       # a folder alone is not enough: the font has to be named
    monkeypatch.setenv("YARDI_FONT", "DejaVu Sans")
    assert movie.caption_filter(ffmpeg) in ("ass", "subtitles")
    film, path = cut_film(client, clips=[{"id": red, "hold": 2}], captions={"lines": [{"text": "Sun come up", "start": 0.5, "end": 1.5}]})
    assert captioned_frames(ffmpeg, plain_path, path) == list(range(12, 36)) and "note" not in film


def commands_run(monkeypatch):
    """Every command line the studio hands to a program from here on, with the folder it was run from."""
    real, seen = subprocess.run, []

    def run(args, *rest, **more):
        seen.append(([str(arg) for arg in args], more.get("cwd")))
        return real(args, *rest, **more)

    monkeypatch.setattr(subprocess, "run", run)
    return seen


def test_a_font_setting_that_cannot_be_used_is_left_out_and_the_card_says_why(client, tmp_path, ffmpeg, monkeypatch):
    red = coloured(client, "red")
    body = dict(clips=[{"id": red, "hold": 1}], captions={"lines": [{"text": "la", "start": 0, "end": 1}]})
    awkward = tmp_path / "we ird,dir[1]:x"
    awkward.mkdir()
    for folder, word in ((tmp_path / "nowhere", "does not exist"), (awkward, "reads as part of a filter")):
        monkeypatch.setenv("YARDI_FONT_DIR", str(folder))
        seen = commands_run(monkeypatch)
        film, _ = cut_film(client, **body)
        assert word in film["note"] and not any("fontsdir" in arg for args, _ in seen for arg in args)
        monkeypatch.undo()
    plain = tmp_path / "my fonts"
    plain.mkdir()
    monkeypatch.setenv("YARDI_FONT_DIR", str(plain))
    monkeypatch.setenv("YARDI_FONT", "Evil,99\nStyle: x")
    seen = commands_run(monkeypatch)
    film, path = cut_film(client, **body)
    assert "not a plain font name" in film["note"] and "YARDI_FONT_DIR" not in film["note"]
    assert any(arg == f"ass=filename=captions.ass:fontsdir={plain}" for args, _ in seen for arg in args) or movie_draws_itself()
    assert frame_count(ffmpeg, path) == 24


def movie_draws_itself():
    import movie

    return movie.caption_filter(movie.ffmpeg_path()) != "ass"


@pytest.mark.parametrize("drawn_by", ["ffmpeg", "studio"])
def test_hostile_caption_text_does_not_reach_ffmpeg_or_change_the_film(client, ffmpeg, monkeypatch, drawn_by):
    dark = coloured(client, DARK)
    clips = [{"id": dark, "hold": len(HOSTILE)}]
    plain, plain_path = cut_film(client, clips=clips)
    if drawn_by == "studio":
        without_subtitle_filter(monkeypatch)
    lines = [{"text": text, "start": n, "end": n + 0.5} for n, text in enumerate(HOSTILE)]      # each for half of its own second
    seen = commands_run(monkeypatch)
    film, path = cut_film(client, clips=clips, captions={"style": "karaoke", "lines": lines})
    ran = list(seen)
    monkeypatch.undo()
    # Nothing a person typed is on any command line: the filter names a file the studio wrote, and ffmpeg is run from its folder.
    for args, cwd in ran:
        for arg in args:
            assert not any(mark in arg for mark in ("forged", "p1", "an8", "Evil", "offset", "early", "Dialogue", "Style", "-->", "pair")), arg
    filters = [(arg, cwd) for args, cwd in ran for arg in args if "captions." in arg]
    wanted = "ass=filename=captions.ass" if drawn_by == "ffmpeg" else (
        "movie=filename=captions.txt:f=concat,scale=out_color_matrix=bt709:out_range=tv,format=yuva420p[captions];[in][captions]overlay=0:0:format=yuv420")
    assert [arg for arg, _ in filters] == [wanted] and "/.cut-" in filters[0][1].replace(os.sep, "/")
    # The film has its structure: as long as before, each line up for its own half second and nothing in between.
    before, after = film_frames(ffmpeg, plain_path), film_frames(ffmpeg, path)
    assert len(after) == len(before) == 24 * len(HOSTILE) and len(pcm(ffmpeg, path)) == len(pcm(ffmpeg, plain_path))
    assert [n for n, (a, b) in enumerate(zip(before, after)) if differing(a, b) > 0] == [
        n * 24 + k for n in range(len(HOSTILE)) for k in range(12)]
    for n in range(len(HOSTILE)):
        assert differing(before[n * 24 + 6], after[n * 24 + 6], TOP) == 0, HOSTILE[n]    # no tag moved a line to the top
        assert differing(before[n * 24 + 6], after[n * 24 + 6]) < 6000, HOSTILE[n]       # and no drawing filled the frame: 300 by 100 is 30,000
    # The files to download are what the writers write from the same lines.
    import captions

    assert film["captions"]["lines"] == captions.check(lines)[0]
    for kind, write in captions.WRITERS.items():
        assert client.get(f"/api/jobs/{film['id']}/captions.{kind}").get_data(as_text=True) == write(film["captions"]["lines"])


def test_captions_come_as_files_that_media_never_serves(client, ffmpeg):
    import captions

    red = coloured(client, "red")
    film, _ = cut_film(client, clips=[{"id": red, "hold": 3}], captions={"style": "karaoke", "lines": SONG[:1] + [
        {"start": 2.0, "end": 3.0, "words": [{"text": "on", "start": 2.0, "end": 2.5}, {"text": "the wall", "start": 2.5, "end": 3.0}]}]})
    track = film["captions"]["lines"]
    kinds = {"srt": "application/x-subrip; charset=utf-8", "lrc": "text/plain; charset=utf-8", "vtt": "text/vtt; charset=utf-8"}
    for kind, write in (("srt", captions.write_srt), ("lrc", captions.write_lrc), ("vtt", captions.write_vtt)):
        res = client.get(f"/api/jobs/{film['id']}/captions.{kind}")
        assert res.status_code == 200 and res.get_data(as_text=True) == write(track)
        assert res.headers["Content-Type"] == kinds[kind]
        assert res.headers["Content-Disposition"] == f'attachment; filename="{film["id"]}.{kind}"'     # a name the studio chose
        assert client.get(f"/media/{film['id']}.{kind}").status_code == 404                           # not a file under /media
    assert "<00:02.50>the wall<00:03.00>" in client.get(f"/api/jobs/{film['id']}/captions.lrc").get_data(as_text=True)
    assert not [name for name in os.listdir(client.application.config["YARDI_OUT"]) if name.endswith((".srt", ".lrc", ".vtt", ".ass"))]
    bare, _ = cut_film(client, clips=[red])
    for path in (f"/api/jobs/{film['id']}/captions.ass", f"/api/jobs/{film['id']}/captions.srt.exe", f"/api/jobs/{film['id']}/captions.SRT",
                 f"/api/jobs/{bare['id']}/captions.srt", f"/api/jobs/{red}/captions.srt", "/api/jobs/nobody/captions.srt"):
        res = client.get(path)
        assert res.status_code == 404 and res.get_json()["error"], path
    assert client.get(f"/api/jobs/{film['id']}/captions.").status_code == 404


def test_a_captions_file_can_be_read_for_the_page(client):
    import captions

    def read(data, name="lyrics.srt", field="captions"):
        return client.post("/api/captions/read", data={field: (io.BytesIO(data), name)}, content_type="multipart/form-data")

    lines_only = [dict(line, words=[]) for line in SONG]
    assert read(captions.write_srt(SONG).encode()).get_json() == {"lines": lines_only}
    assert read(captions.write_lrc(SONG).encode(), "song.txt").get_json() == {"lines": SONG}       # what is inside decides, not the name
    for data, status, word in ((b"no times in here", 400, "No timed lines"), (b"x" * (captions.MAX_BYTES + 1), 413, "KB"),
                               (bytes(range(256)), 400, "No timed lines")):
        res = read(data)
        assert res.status_code == status and word in res.get_json()["error"]
    assert read(b"x", field="file").status_code == 400
    assert client.post("/api/captions/read", json={"captions": "x"}).status_code == 400


@pytest.mark.parametrize("sent, word", [
    ("yes", "style and lines"), (["la"], "style and lines"), (True, "style and lines"), (7, "style and lines"),
    ({"style": "comic", "lines": ["la"]}, "caption style"), ({"style": ["clean"], "lines": ["la"]}, "caption style"),
    ({"style": "../../etc/passwd", "lines": ["la"]}, "caption style"),
    ({"from_voice": "yes"}, "true or false"), ({"from_voice": 1}, "true or false"),
    ({"from_voice": True, "lines": ["la"]}, "not both"),
    ({"from_voice": True}, "need a voiceover"),
    ({}, "at least one"), ({"style": "clean"}, "at least one"), ({"lines": []}, "at least one"), ({"from_voice": False}, "at least one"),
    ({"lines": ["la"] * 501}, "up to 500"),
    ({"lines": ["la " * 70]}, "longer than"),
    ({"lines": [{"text": "la", "start": 1, "end": 1}]}, "start and an end"),
    ({"lines": [{"text": "la", "start": 0, "end": int("9" * 400)}]}, "start and an end"),
    ({"lines": [{"text": "la", "start": "soon", "end": 2}]}, "start and an end"),
    ({"lines": [{"text": "a", "start": 0, "end": 2}, {"text": "b", "start": 1, "end": 3}]}, "in order"),
    ({"lines": [{"start": 0, "end": 1, "words": [{"text": "la", "start": 0, "end": 2}]}]}, "inside the line"),
    ({"lines": [{"text": "la", "start": 0, "end": 1, "words": {"text": "la"}}]}, "not a list"),
])
def test_captions_that_cannot_be_used_are_refused_with_a_reason(client, ffmpeg, sent, word):
    red = coloured(client, "red")
    res = client.post("/api/movie", json={"clips": [red], "captions": sent})
    assert res.status_code == 400 and word in res.get_json()["error"], res.get_json()


def test_caption_requests_that_json_itself_lets_through_are_refused(client, ffmpeg):
    red = coloured(client, "red")
    for number in ("NaN", "Infinity", "-Infinity", "1e999"):               # Python reads these as numbers that are not times
        raw = '{"clips": ["%s"], "captions": {"lines": [{"text": "la", "start": 0, "end": %s}]}}' % (red, number)
        res = client.post("/api/movie", data=raw, content_type="application/json")
        assert res.status_code == 400 and "start and an end" in res.get_json()["error"], number
    recording = send(client, "audio", tone_wav(seconds=1.0), "me.wav", speech="1").get_json()
    res = client.post("/api/movie", json={"clips": [red], "voice": recording["id"], "captions": {"from_voice": True}})
    assert res.status_code == 400 and "no word times" in res.get_json()["error"]       # a recording was never timed word by word
    res = client.post("/api/movie", json={"clips": [red], "captions": None})
    assert res.status_code == 202 and wait(client, res.get_json()["id"], timeout=60)["captions"] is None     # no captions is fine


def test_config_says_how_captions_are_drawn(client, ffmpeg):
    cfg = client.get("/api/config").get_json()
    assert [style["id"] for style in cfg["captions"]["styles"]] == ["clean", "karaoke", "lower-third"]
    assert [style["name"] for style in cfg["captions"]["styles"]] == ["Clean", "Karaoke", "Lower third"]
    assert cfg["captions"]["filter"] in ("ass", "subtitles", None) and cfg["ready"]["caption_filter"] == bool(cfg["captions"]["filter"])
    assert cfg["captions"]["max_lines"] == 500 and cfg["captions"]["max_chars"] == 200
    assert cfg["captions"]["hold"] == 10.0 and cfg["captions"]["last"] == 4.0


def test_an_ffmpeg_named_by_a_path_from_here_still_cuts_a_captioned_film(client, ffmpeg, monkeypatch):
    """ffmpeg is run from the cut's own folder to read the captions, so a path counted from this folder must still find it."""
    import movie

    monkeypatch.setenv("YARDI_FFMPEG", os.path.relpath(ffmpeg))
    assert os.path.isabs(movie.ffmpeg_path()) and os.path.samefile(movie.ffmpeg_path(), ffmpeg)
    assert movie.caption_filter(movie.ffmpeg_path()) in ("ass", "subtitles")
    red = coloured(client, "red")
    film, path = cut_film(client, clips=[{"id": red, "hold": 1}], look="warm", captions={"lines": [{"text": "la", "start": 0, "end": 1}]})
    assert "note" not in film and frame_count(ffmpeg, path) == 24
