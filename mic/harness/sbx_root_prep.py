"""Make harbor's hf-sandbox environment work with huggingface_hub >= 2.7, where dedicated sandboxes run commands as an
unprivileged user (uid >= 20000, HOME=/sbx/home) and the task images' paths are root-owned.

The sandbox job's start script (huggingface_hub._sandbox._BOOTSTRAP_DOWNLOAD) still runs as root, before the sandbox
server drops privileges. This patches the installed huggingface_hub so that script first prepares the image for an
unprivileged agent: `/` and `/opt` become sticky world-writable (like /tmp), so harbor creates its own folders
(/logs, /tests, /runtime, ...) and ours (/opt/lean-gate) as the sandbox user and owns them (harbor's tar uploads set the
target folder's mode, which only its owner may do: pre-creating them as root fails with "Operation not permitted");
the task repository (/app) is writable, /root/.cache is usable, and git trusts the repositories.
The server's digest check that follows is unchanged.

  python sbx_root_prep.py          (in the job container, after installing harbor / huggingface_hub)
"""
import huggingface_hub._sandbox as s

PREP = r"""# root setup for an unprivileged agent (mic/harness/sbx_root_prep.py)
chmod 1777 / /opt 2>/dev/null || true
[ -d /app ] && chmod -R a+rwX /app 2>/dev/null || true
[ -d /root ] && chmod a+rx /root && mkdir -p /root/.cache && chmod -R a+rwX /root/.cache 2>/dev/null || true
git config --system --add safe.directory '*' 2>/dev/null || true
"""
ANCHOR = "set -e\n"

p = s.__file__
src = open(p).read()
if "mic/harness/sbx_root_prep.py" in src:
    print("sbx_root_prep: already patched")
else:
    old = '_BOOTSTRAP_DOWNLOAD = """\\\n' + ANCHOR
    assert src.count(old) == 1, "huggingface_hub._sandbox changed: start-script anchor not found"
    open(p, "w").write(src.replace(old, '_BOOTSTRAP_DOWNLOAD = """\\\n' + PREP + ANCHOR))
    print(f"sbx_root_prep: patched {p} (huggingface_hub {__import__('huggingface_hub').__version__})")
