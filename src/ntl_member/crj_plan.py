"""Ordered opus085 CRJ stages, printable before any environment is installed."""

NAMES = (
    "preflight",
    "probe",
    "sources",
    "data",
    "d1_stage1",
    "d1_stage2",
    "evaluate",
    "package",
    "report",
)
DETAILS = (
    "CPU: verify the A1 run by digest, official train, folds and V31 source",
    "GPU: pool-only S1 readout on synthetic anchors, VRAM and throughput, V31 parity",
    "network: replay the pinned extra-source files and the native yardstick anonymously",
    "CPU: audit, net-new tables equal to the committed report, D1 pool and gate",
    "GPU: stage 1 on the D1 sample, checkpointed (skipped when the D1 gate fails)",
    "GPU: S1 readout and five folds plus full stage 2 (skipped when the D1 gate fails)",
    "CPU: four arms, native composite, nested re-judge, prompt bootstrap, decision",
    "GPU: S1 export, fold-0 parity, anchors, rules, MANIFEST (skipped on withdraw)",
    "CPU: whitelisted public report",
)


def print_plan() -> None:
    for i, (name, detail) in enumerate(zip(NAMES, DETAILS, strict=True)):
        print(f"{i:02d} {name}: {detail}")


if __name__ == "__main__":
    print_plan()
