"""Speech written down in the alphabet as one request to the kernel, against a transcript of each utterance.
args: plan.json audio-folder [seconds]
``plan.json`` holds ``utterances``: for each its name, its language and the sounds a transcriber gave for it, in
order; and optionally ``alike``: symbols that the transcripts of different languages use for what is here counted as
one sound, each with the symbol to count it as; ``symbols``: for a language, the symbols to choose among; and
``texts``: for a language, transcribed texts of it, by which the language is known before any of its speech is
written down (one request for each such language). ``audio-folder`` holds ``<utterance>.mp3``. Every utterance is
one request for text in the alphabet from its waveform, with the known language or the language's symbols beside it
where the plan gives them. What is written and what was meant are
each brought to the alphabet's own writing of a sound, and the fewest sounds to put in, take out or change to turn
one into the other are counted. Prints one JSON object: for each language the utterances, the sounds meant, the
errors for every hundred of them, and one utterance as meant and as written; the time a request takes. Stops taking
up new utterances after ``seconds`` (default 240); they are taken a language in turn, so what is finished is even
over the languages."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from nca.abi import Request, seq_type
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install
from nca.thinking import through
from nca.workspace import Workspace

from nca_phonetics import IPA, KNOWN, WAVE, alphabet


def decoded(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-threads", "1", "-v", "error", "-i", str(path), "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def edits(written: list[str], meant: list[str]) -> int:
    """The fewest sounds to put in, take out or change."""
    row = list(range(len(meant) + 1))
    for i, a in enumerate(written, 1):
        fresh = [i]
        for j, b in enumerate(meant, 1):
            fresh.append(min(row[j] + 1, fresh[j - 1] + 1, row[j - 1] + (a != b)))
        row = fresh
    return row[-1]


def main() -> None:
    plan, audio = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 240.0
    alike, choices, texts = plan.get("alike", {}), plan.get("symbols", {}), plan.get("texts", {})

    def one(symbol: str) -> str:
        symbol = alike.get(symbol, symbol)
        try:
            symbol = alphabet.symbol(alphabet.described(symbol))
        except alphabet.Unknown:
            pass
        return alike.get(symbol, symbol)

    store = Store()
    kernel = Kernel(install(store, discover(store).resolve("nca.phonetics")))
    known = {language: through(kernel, Workspace(), budget=4)(Request(KNOWN.type(), ((seq_type(IPA.type()), tuple(told)),), required=frozenset({0}))).value
             for language, told in texts.items()}
    by_language: dict[str, list[dict]] = defaultdict(list)
    for utterance in plan["utterances"]:
        by_language[utterance["language"]].append(utterance)
    order = [group[k] for k in range(max(map(len, by_language.values()))) for group in by_language.values() if k < len(group)]
    began, took = time.monotonic(), []
    counted: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    shown: dict[str, dict[str, str]] = {}
    for utterance in order:
        if time.monotonic() - began > seconds:
            break
        wave = decoded(audio / f"{utterance['name']}.mp3")
        given = [(WAVE.type(), wave)]
        if utterance["language"] in known:
            given.append((KNOWN.type(), known[utterance["language"]]))
        elif utterance["language"] in choices:
            given.append((seq_type(IPA.type()), tuple(choices[utterance["language"]])))
        start = time.monotonic()
        text = through(kernel, Workspace(), budget=4)(Request(IPA.type(), tuple(given), required=frozenset(range(len(given))))).value
        took.append(time.monotonic() - start)
        written, meant = [one(symbol) for symbol in text.split()], [one(symbol) for symbol in utterance["sounds"]]
        tally = counted[utterance["language"]]
        tally[0] += 1; tally[1] += len(meant); tally[2] += edits(written, meant)
        shown.setdefault(utterance["language"], {"name": utterance["name"], "meant": " ".join(meant), "written": " ".join(written)})
    report = {language: {"utterances": n, "sounds": sounds, "errors a hundred": round(100.0 * wrong / max(sounds, 1), 1), "example": shown[language]}
              for language, (n, sounds, wrong) in sorted(counted.items())}
    print(json.dumps({"languages": report, "seconds a request": round(float(np.mean(took)), 3) if took else None,
                      "wall": round(time.monotonic() - began)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
