"""The human's side of the conversation: menus picked with the headset.

The headset reliably tells apart four flickering boxes, so the human speaks
through short menus of four boxes each. Two looks (a menu, then an item) reach
any phrase. The fourth box is always the safe way out: "Stop" at the top
level, "Back" inside a menu.

An action is a plain tuple the conversation engine understands:
  ("say", word)                  say a word to the animal
  ("offer", word)                ask "do you want <word>?" and wait for an answer
  ("choice", word_a, word_b)     ask "which one?" and wait for an answer
  ("followup", True/False/None)  record whether the animal took what it asked for
  ("judge", "left"/"right"/None/"void")  watch mode: report where the animal went
  ("came",)                      watch mode: report that the animal came over on its own
  ("ignore",)                    do nothing
"""

from dataclasses import dataclass, field

from .words import GIVABLE, WORD_BY_KEY, ask_text, gave_text

N_BOXES = 4


@dataclass
class Item:
    label: str
    action: tuple | None = None   # leaf: what to do
    submenu: "Menu | None" = None  # branch: where to go
    back: bool = False             # leave this menu


@dataclass
class Menu:
    title: str
    items: list = field(default_factory=list)

    def __post_init__(self):
        if len(self.items) != N_BOXES:
            raise ValueError(f"Menu '{self.title}' needs exactly {N_BOXES} items, got {len(self.items)}")


def _label(key: str) -> str:
    return WORD_BY_KEY[key].label.capitalize()


def build_root(offer_words: tuple, choice: tuple, name: str = "the animal", watch: bool = False) -> Menu:
    """Top-level menu. offer_words: up to two words to offer; choice: the two words for "which one?".

    watch=True is for animals you watch and report on: the third box becomes
    "came over on its own", which is how such an animal starts an exchange."""
    back = Item("Back", back=True)
    offers = [Item(ask_text(w), ("offer", w)) for w in offer_words[:2]]
    while len(offers) < 2:
        offers.append(Item("(empty)", ("ignore",)))
    a, b = choice
    say = Menu("Say something", [
        Item("Hello, I'm here.", ("say", "hello")),
        Item("Food is here.", ("say", "food")),
        Item("All clear, you're safe.", ("say", "calm")),
        back,
    ])
    ask = Menu(f"Ask {name}", [
        offers[0],
        offers[1],
        Item(f"Which one: {_label(a).lower()} or {_label(b).lower()}?", ("choice", a, b)),
        back,
    ])
    answer = Menu(f"Answer {name}", [
        Item("Yes. OK.", ("say", "yes")),
        Item("No. Not now.", ("say", "no")),
        Item("All done.", ("say", "done")),
        back,
    ])
    third = Item(f"{name} came over on its own", ("came",)) if watch else Item(f"Answer {name}", submenu=answer)
    return Menu("What do you want to do?", [
        Item("Say something", submenu=say),
        Item(f"Ask {name} something", submenu=ask),
        third,
        Item("Stop (send nothing)", ("ignore",)),
    ])


def judge_menu(name: str) -> Menu:
    """Watch mode: you report where the animal went. You are not told which word was where.

    LEFT and RIGHT are the watcher's own left and right, as they face the tank."""
    return Menu(f"Watch {name}. LEFT and RIGHT are your own left and right, as you face the tank. "
                "When it has clearly gone to a side, or clearly not, look at the matching box.", [
        Item("Went to your LEFT", ("judge", "left")),
        Item("Went to your RIGHT", ("judge", "right")),
        Item("Stayed away", ("judge", None)),
        Item("Not sure (skip this one)", ("judge", "void")),
    ])


def reply_menu(word: str | None, choice: tuple, name: str, offer: str | None = None) -> Menu:
    """Shown when the animal starts the exchange by using a word on its own. word=None means a visit
    (it came over to a side or station, with no word)."""
    a, b = choice
    if word is None or word not in GIVABLE:
        # HELLO, YES, NO... or simply coming over to a station: there is nothing to hand
        # over, so the natural reply is a greeting or a question.
        ask = (Item(f"Ask: {ask_text(offer)}", ("offer", offer)) if offer
               else Item("(empty)", ("ignore",)))
        title = (f"{name} came over on its own. Your reply?" if word is None
                 else f"{name} said {WORD_BY_KEY[word].label}. Your reply?")
        return Menu(title, [
            Item("Hello, I'm here.", ("say", "hello")),
            ask,
            Item(f"Ask: {_label(a).lower()} or {_label(b).lower()}?", ("choice", a, b)),
            Item("Say nothing", ("ignore",)),
        ])
    return Menu(f"{name} said {WORD_BY_KEY[word].label}. Your reply?", [
        Item("Yes. OK.", ("grant", word)),
        Item("No. Not now.", ("deny", word)),
        Item(f"Ask: {_label(a).lower()} or {_label(b).lower()}?", ("choice", a, b)),
        Item("Say nothing", ("ignore",)),
    ])


def find_path(menu: Menu, action: tuple, _seen=None) -> list | None:
    """Which boxes to pick, in order, to reach `action` from `menu`. None if it is not there."""
    for i, item in enumerate(menu.items):
        if item.action == action:
            return [i]
        if item.submenu is not None:
            rest = find_path(item.submenu, action)
            if rest is not None:
                return [i] + rest
    return None


def followup_menu(word: str, name: str) -> Menu:
    """Shown after the animal asked for, or chose, something and the human provided it."""
    did, yes, no = gave_text(word, name)
    return Menu(f"{did} What did {name} do?", [
        Item(f"{name} {yes}", ("followup", True)),
        Item(f"{name} {no}", ("followup", False)),
        Item("Could not give it", ("followup", None)),
        Item("Not sure (skip)", ("followup", None)),
    ])


class Navigator:
    """Tracks where the human is in the menus."""

    def __init__(self, root: Menu):
        self.root = root
        self.stack = [root]

    @property
    def current(self) -> Menu:
        return self.stack[-1]

    def labels(self) -> list:
        return [i.label for i in self.current.items]

    def at_root(self) -> bool:
        return len(self.stack) == 1

    def show(self, menu: Menu) -> None:
        """Jump straight to a one-off menu (a reply or a follow-up question)."""
        self.stack = [self.root, menu]

    def home(self) -> None:
        self.stack = [self.root]

    def select(self, index: int):
        """Choose box `index`. Returns an action tuple, or None if it only moved between menus."""
        item = self.current.items[index]
        if item.back:
            self.home()
            return None
        if item.submenu is not None:
            self.stack.append(item.submenu)
            return None
        self.home()
        return item.action
