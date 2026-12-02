/-
  Examples/NanoChat/Execution.lean

  nanochat's `execute_code` (`nanochat/execution.py`): Python code run by a
  fresh `python3`, the first on the caller's `PATH` (upstream runs its own
  interpreter), in a temporary directory, with a scrubbed environment, no
  stdin, a 256 MiB memory limit, destructive functions disabled and the
  process killed after the timeout. Not a security sandbox.
-/

namespace Examples.NanoChat.Execution

/-- Upstream's `GUARD` with the 256 MiB limit, then the code given as the first argument. -/
def program : String := "
import faulthandler, builtins, os, shutil, subprocess, sys
maximum_memory_bytes = 268435456
if maximum_memory_bytes is not None and sys.platform != \"darwin\":
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
    resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
    resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))
faulthandler.disable()
builtins.exit = None
builtins.quit = None
builtins.help = None
os.environ[\"OMP_NUM_THREADS\"] = \"1\"
for name in (\"kill\", \"system\", \"putenv\", \"remove\", \"removedirs\", \"rmdir\", \"fchdir\",
             \"setuid\", \"fork\", \"forkpty\", \"killpg\", \"rename\", \"renames\", \"truncate\",
             \"replace\", \"unlink\", \"fchmod\", \"fchown\", \"chmod\", \"chown\", \"chroot\",
             \"lchflags\", \"lchmod\", \"lchown\", \"getcwd\", \"chdir\"):
    setattr(os, name, None)
for name in (\"rmtree\", \"move\", \"chown\"):
    setattr(shutil, name, None)
subprocess.Popen = None
code = sys.argv[1]
for name in (\"ipdb\", \"joblib\", \"resource\", \"psutil\", \"tkinter\"):
    sys.modules[name] = None
exec(compile(code, '<llm>', 'exec'), {'__name__': '__main__'})
"

/-- The first `python3` on `PATH`. -/
def python : IO System.FilePath := do
  let dirs := ((← IO.getEnv "PATH").getD "").splitOn ":"
  for d in dirs do
    let p : System.FilePath := (d : System.FilePath) / "python3"
    if !d.isEmpty && (← p.pathExists) then return p
  throw <| IO.userError "no python3 on PATH"

/-- Whether `code` exits normally within `timeoutSeconds`. -/
def succeeds (code : String) (timeoutSeconds : Nat := 5) : IO Bool := do
  let python ← python
  IO.FS.withTempDir fun dir => do
    let child ← IO.Process.spawn {
      cmd := "env"
      args := #["-i", "PATH=/usr/bin:/bin", "timeout", "-s", "KILL", toString timeoutSeconds,
                python.toString, "-c", program, code]
      cwd := dir, stdin := .null, stdout := .null, stderr := .null }
    pure ((← child.wait) == 0)

end Examples.NanoChat.Execution
