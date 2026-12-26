"""Host guard for a boot whose kernel journal has outgrown the baseline read of `gpu_host_guard.py`.

Before each job `gpu_guard.check_kernel` reads the boot's whole kernel journal (at most 50,001 records, in 3
seconds and 64 MiB) and refuses when a bound is reached, because it has then not seen the whole boot. A boot that
runs for days with a GPU that logs every runtime resume passes those bounds without any fault. This wrapper runs
the same guard, unchanged, with a larger baseline read: at most BASELINE_RECORDS records in BASELINE_SECONDS
seconds and BASELINE_BYTES bytes. Every record of the boot is still parsed and matched against the same fault
patterns by the retained code, the read still refuses when its bound is reached, and the reads made while a job
runs keep their limits. No retries, host recovery or driver action.
"""

import sys

import gpu_guard as retained
import gpu_host_guard as base

RETAINED_RECORDS = 50001
RETAINED_READ = {"timeout": 3, "limit": 64 * 1024 * 1024}
BASELINE_RECORDS = 1_000_001
BASELINE_SECONDS = 30
BASELINE_BYTES = 1024 * 1024 * 1024


def install():
    probe, parse = base.HostEvidence.probe, retained.parse_journal

    def probe_longboot(self, name, command, **kwargs):
        if name == "kernel-baseline":
            index = command.index("-n")
            if command[index + 1] != str(RETAINED_RECORDS) or kwargs != RETAINED_READ:
                raise retained.GuardError("unexpected baseline read")
            command = [*command[:index + 1], str(BASELINE_RECORDS), *command[index + 2:]]
            kwargs = {"timeout": BASELINE_SECONDS, "limit": BASELINE_BYTES}
        return probe(self, name, command, **kwargs)

    def parse_journal(text, boot, limit):
        return parse(text, boot, BASELINE_RECORDS if limit == RETAINED_RECORDS else limit)

    base.HostEvidence.probe, retained.parse_journal = probe_longboot, parse_journal


if __name__ == "__main__":
    install()
    sys.exit(base.main())
