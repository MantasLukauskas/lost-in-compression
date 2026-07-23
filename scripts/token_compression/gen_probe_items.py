"""Case-marking probe generator (draft for native-speaker validation).

Design: minimal pairs where thematic roles (who did what to whom) are carried
by CASE ENDINGS in Lithuanian (OVS order, natural in LT) but by WORD ORDER in
English. A passage embeds the critical sentence between filler sentences; the
MCQ asks who performed the action. If compression strips grammatical cues, the
model should misassign roles more often in LT than in EN.

Output: results/token_compression/pilot/probe_items_draft.csv
MUST be reviewed by a native speaker before any evaluation run.
"""

import itertools

import pandas as pd

from config import RESULTS_DIR

# (nom_masc, acc_masc) / (nom_fem, acc_fem) noun pairs + EN glosses.
ACTORS = [
    ("mokytoja", "mokytoją", "the teacher", "F"),
    ("gydytoja", "gydytoją", "the doctor", "F"),
    ("kaimynas", "kaimyną", "the neighbor", "M"),
    ("studentas", "studentą", "the student", "M"),
    ("direktorė", "direktorę", "the director", "F"),
    ("brolis", "brolį", "the brother", "M"),
]

# (lt_past_3, en_past) transitive verbs.
VERBS = [
    ("pagyrė", "praised"),
    ("pakvietė", "invited"),
    ("aplenkė", "overtook"),
    ("pastebėjo", "noticed"),
    ("apkabino", "hugged"),
]

FILLER_LT = (
    "Vakar mieste vyko didelė šventė. Žmonių buvo daug, visi skubėjo į pagrindinę aikštę. {crit} "
    "Vėliau visi kartu nuėjo vakarieniauti."
)
FILLER_EN = (
    "Yesterday there was a big celebration in town. There were many people, everyone was hurrying "
    "to the main square. {crit} Later everyone went to dinner together."
)


def build() -> pd.DataFrame:
    rows = []
    idx = 0
    for (a, verb) in itertools.product(itertools.combinations(ACTORS, 2), VERBS):
        (nom1, acc1, en1, _g1), (nom2, acc2, en2, _g2) = a
        lt_verb, en_verb = verb
        # OVS: object first — roles ONLY recoverable from case endings.
        crit_lt = f"{acc2.capitalize()} {lt_verb} {nom1}."
        # EN equivalent meaning: subject1 verb object2 (SVO carries roles).
        crit_en = f"{en1.capitalize()} {en_verb} {en2}."
        question_lt = f"Kas {lt_verb} {acc2}?"
        question_en = f"Who {en_verb} {en2}?"
        options = [en1, en2, "both", "not stated"]
        # Lithuanian 'both' agrees in gender: abi (F+F), abu (M or mixed).
        both_lt = "abi" if _g1 == "F" and _g2 == "F" else "abu"
        options_lt = [nom1, nom2, both_lt, "nepasakyta"]
        rows.append(
            {
                "probe_id": f"cm{idx:03d}",
                "passage_lt": FILLER_LT.format(crit=crit_lt),
                "passage_en": FILLER_EN.format(crit=crit_en),
                "question_lt": question_lt,
                "question_en": question_en,
                "options_lt": " | ".join(options_lt),
                "options_en": " | ".join(options),
                "correct_option": 0,
                "critical_lt": crit_lt,
                "critical_en": crit_en,
                "phenomenon": "case_marking_OVS",
                "needs_native_check": True,
            }
        )
        idx += 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build()
    out = RESULTS_DIR / "probe_items_draft.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} probe items -> {out}")
    print("\nPavyzdys:")
    r = df.iloc[0]
    print(" LT:", r["critical_lt"], "| Klausimas:", r["question_lt"], "| Atsakymas:", r["options_lt"].split(" | ")[0])
    print(" EN:", r["critical_en"], "| Question:", r["question_en"])
