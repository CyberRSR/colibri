"""Exercise CUDA chain/tier table discovery before initialization with a stub DLL."""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent.parent
CC = os.environ.get("CC", "gcc")


@unittest.skipUnless(os.name == "nt" and shutil.which(CC), "requires Windows and MinGW gcc")
class CudaLoaderEarlyOpsTest(unittest.TestCase):
    def run_probe(self, discovery=True, chain=True, tier=True, backend=True):
        with tempfile.TemporaryDirectory(prefix="coli loader early ops ") as tmp:
            root = Path(tmp)
            host = root / "probe.c"
            host.write_text(
                '''#include <stdio.h>
#include "backend_cuda.h"
#include "cuda_chain.h"
#include "cu_tier_ops.h"
int main(void) {
    int device = 0;
    printf("visible=%d\\n", coli_cuda_available_device_count());
    printf("chain=%d\\n", coli_cuda_chain_ops() != NULL);
    printf("tier=%d\\n", coli_cuda_tier_ops() != NULL);
    printf("before=%d\\n", coli_cuda_device_count());
    printf("init=%d\\n", coli_cuda_init(&device, 1));
    printf("after=%d\\n", coli_cuda_device_count());
    coli_cuda_shutdown();
    return 0;
}
''',
                encoding="ascii",
            )

            def build(*args):
                proc = subprocess.run(
                    [shutil.which(CC), *map(str, args)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

            build("-DCOLI_CUDA", "-I", HERE, host, HERE / "backend_loader.c", "-o", root / "probe.exe")
            if backend:
                source = (HERE / "backend_loader.c").read_text(encoding="utf-8")
                names = re.findall(r"^\s+RESOLVE(?:_OPT)?\((\w+),", source, re.M)
                bodies = {
                    "init": "int coli_cuda_init(const int *d, int n) { (void)d; count=n; return 1; }",
                    "shutdown": "void coli_cuda_shutdown(void) { count=0; }",
                    "device_count": "int coli_cuda_device_count(void) { return count; }",
                    "available_device_count": "int coli_cuda_available_device_count(void) { return 2; }",
                    "chain_ops": (
                        "const void *coli_cuda_chain_ops(void) { "
                        "static int ops; return &ops; }"
                    ),
                    "tier_ops": (
                        "const void *coli_cuda_tier_ops(void) { "
                        "static int ops; return &ops; }"
                    ),
                }
                lines = ["static int count;"]
                for name in names:
                    if name == "available_device_count" and not discovery:
                        continue
                    if name == "chain_ops" and not chain:
                        continue
                    if name == "tier_ops" and not tier:
                        continue
                    body = bodies.get(name, "int coli_cuda_%s(void) { return 0; }" % name)
                    lines.append("__declspec(dllexport) " + body)
                stub = root / "stub.c"
                stub.write_text("\n".join(lines) + "\n", encoding="ascii")
                build("-shared", "-DCOLI_CUDA", "-I", HERE, stub, "-o", root / "coli_cuda.dll")
            proc = subprocess.run([str(root / "probe.exe")], capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return proc

    def test_chain_and_tier_tables_precede_init(self):
        proc = self.run_probe()
        self.assertEqual(
            proc.stdout.splitlines(),
            ["visible=2", "chain=1", "tier=1", "before=0", "init=1", "after=1"],
        )

    def test_old_dll_still_allows_explicit_init(self):
        proc = self.run_probe(discovery=False, chain=False, tier=False)
        self.assertEqual(
            proc.stdout.splitlines(),
            ["visible=0", "chain=0", "tier=0", "before=0", "init=1", "after=1"],
        )

    def test_missing_dll_returns_sentinels(self):
        proc = self.run_probe(backend=False)
        self.assertEqual(
            proc.stdout.splitlines(),
            ["visible=0", "chain=0", "tier=0", "before=0", "init=0", "after=0"],
        )


if __name__ == "__main__":
    unittest.main()
