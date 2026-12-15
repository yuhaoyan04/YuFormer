"""Linux-only Python verifier isolation; unavailable setup is an infra error.

Uses separate user/mount/PID/network namespaces, chroot, dropped capabilities,
seccomp, empty environment and bounded CPU/memory/output. This is a tested local
component, not a claim of a formally certified multi-tenant sandbox.
"""
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time


SETUP = r'''
set -eu
root="$1"
ready="$2"
fail() { printf '%s\n' "SANDBOX_SETUP_FAILURE:$1" >&2; exit 97; }

# Helpers used below must be available before any bind mounts are created.
for helper in cat findmnt tac mount chroot rm; do
    command -v "$helper" >/dev/null 2>&1 || fail "required setup helper missing: $helper"
done
case "$root$ready" in *'
'*) fail 'newline in setup path' ;; esac
last_cap="$(cat /proc/sys/kernel/cap_last_cap)" || fail 'cannot read capability limit'
mount --make-rprivate / || fail 'cannot make mount propagation private'

remount_tree_readonly() {
    bind_root="$1"
    targets="$root/tmp/.yuformer-mount-targets.$$"
    reversed="$root/tmp/.yuformer-mount-targets-reversed.$$"
    findmnt -R -n -r -o TARGET "$bind_root" > "$targets" || fail 'cannot enumerate recursive bind mounts'
    [ -s "$targets" ] || fail 'recursive bind mount list is empty'
    tac "$targets" > "$reversed" || fail 'cannot reverse recursive bind mount list'
    saw_bind_root=0
    while IFS= read -r target; do
        [ -n "$target" ] || fail 'empty mount target in recursive list'
        case "$target" in
            "$bind_root") saw_bind_root=1 ;;
            "$bind_root"/*) ;;
            *) fail 'mount target escaped recursive bind root' ;;
        esac
        mount -o remount,bind,ro "$target" || fail 'read-only remount failed'
        options="$(findmnt -n -o OPTIONS --target "$target")" || fail 'cannot verify remounted options'
        case ",$options," in
            *,ro,*) ;;
            *) fail 'remounted target is not read-only' ;;
        esac
    done < "$reversed"
    [ "$saw_bind_root" -eq 1 ] || fail 'recursive list omitted bind root'
    rm -f "$targets" "$reversed" || fail 'cannot remove mount-list scratch files'
}

for directory in usr lib lib64; do
    mount --rbind "/$directory" "$root/$directory" || fail "cannot bind /$directory"
    remount_tree_readonly "$root/$directory"
done
mount --bind "$root/work" "$root/work" || fail 'cannot bind work directory'
mount -o remount,bind,ro "$root/work" || fail 'cannot make work directory read-only'
work_options="$(findmnt -n -o OPTIONS --target "$root/work")" || fail 'cannot verify work mount'
case ",$work_options," in *,ro,*) ;; *) fail 'work mount is not read-only' ;; esac
# /tmp is intentionally a separate writable, bounded tmpfs for candidate scratch.
mount -t tmpfs -o size=32m,nosuid,nodev,noexec tmpfs "$root/tmp" || fail 'cannot create bounded scratch tmpfs'
exec chroot "$root" /usr/bin/python3.10 -I -S -B /work/bootstrap.py "$ready" "$last_cap"
'''

BOOTSTRAP = r'''
import ctypes, os, resource, runpy, sys
try:
    libc=ctypes.CDLL(None,use_errno=True)
    last_cap=int(sys.argv[2])
    if not 0<=last_cap<128:raise RuntimeError('unexpected capability range')
    for capability in range(last_cap+1):
        if libc.prctl(24,capability,0,0,0)!=0:raise RuntimeError('capability bounding drop failed')
    if libc.prctl(38,1,0,0,0)!=0:raise RuntimeError('no-new-privileges failed')
    class Header(ctypes.Structure):_fields_=[('version',ctypes.c_uint32),('pid',ctypes.c_int)]
    class Data(ctypes.Structure):_fields_=[('effective',ctypes.c_uint32),('permitted',ctypes.c_uint32),('inheritable',ctypes.c_uint32)]
    header=Header(0x20080522,0);caps=(Data*2)()
    if libc.capset(ctypes.byref(header),ctypes.byref(caps))!=0:raise RuntimeError('capability clearing failed')
    if libc.capget(ctypes.byref(header),ctypes.byref(caps))!=0 or any(v.effective or v.permitted or v.inheritable for v in caps):
        raise RuntimeError('capability clearing verification failed')
    resource.setrlimit(resource.RLIMIT_CPU,(2,2))
    resource.setrlimit(resource.RLIMIT_AS,(256*1024**2,256*1024**2))
    resource.setrlimit(resource.RLIMIT_FSIZE,(256*1024,256*1024))
    resource.setrlimit(resource.RLIMIT_NOFILE,(32,32))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    lib=ctypes.CDLL('/lib/x86_64-linux-gnu/libseccomp.so.2')
    lib.seccomp_init.argtypes=[ctypes.c_uint32];lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p];lib.seccomp_syscall_resolve_name.restype=ctypes.c_int
    lib.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]
    lib.seccomp_load.argtypes=[ctypes.c_void_p];lib.seccomp_load.restype=ctypes.c_int
    context=lib.seccomp_init(0x7fff0000)
    if not context:raise RuntimeError('seccomp context unavailable')
    names=['clone','clone3','fork','vfork','execve','execveat','unshare','setns','mount','umount2',
           'pivot_root','chroot','ptrace','bpf','perf_event_open','open_by_handle_at',
           'io_uring_setup','process_vm_readv','process_vm_writev','socket','connect']
    for name in names:
        number=lib.seccomp_syscall_resolve_name(name.encode())
        if number>=0 and lib.seccomp_rule_add(context,0x00050001,number,0)!=0:
            raise RuntimeError('seccomp rule failed')
    if lib.seccomp_load(context)!=0:raise RuntimeError('seccomp load failed')
except BaseException as exc:
    print('SANDBOX_SETUP_FAILURE:'+str(exc),file=sys.stderr);sys.exit(99)
os.write(int(sys.argv[1]),b'READY\n');os.close(int(sys.argv[1]))
sys.argv=['/work/main.py']
os.chdir('/tmp')
runpy.run_path('/work/main.py',run_name='__main__')
'''


def run_python(source,stdin='',*,wall_seconds=4,artifact_root=None):
    if not isinstance(source,str) or len(source.encode())>128*1024:
        raise ValueError('source must fit128KiB budget')
    if not isinstance(stdin,str) or len(stdin.encode())>4*1024**2 or not 0<wall_seconds<=15:
        raise ValueError('invalid input or wall-time budget')
    for binary in ['/usr/bin/unshare','/usr/bin/mount','/usr/sbin/chroot',
                   '/usr/bin/python3.10','/lib/x86_64-linux-gnu/libseccomp.so.2']:
        if not Path(binary).is_file():return {'status':'INFRA_ERROR','reason':'required sandbox runtime missing: '+binary}
    with tempfile.TemporaryDirectory(prefix='yuformer-verifier-',dir=artifact_root) as directory:
        base=Path(directory);root=base/'root';root.mkdir()
        for name in ['usr','lib','lib64','work','tmp']: (root/name).mkdir()
        (root/'work/main.py').write_text(source)
        (root/'work/bootstrap.py').write_text(BOOTSTRAP)
        (base/'input').write_text(stdin)
        began=time.monotonic();timed_out=False
        ready_read,ready_write=os.pipe()
        with (base/'input').open('rb') as inp,(base/'stdout').open('wb') as out,(base/'stderr').open('wb') as err:
            proc=subprocess.Popen(['/usr/bin/unshare','--user','--map-root-user','--net','--mount','--pid','--fork','--kill-child',
                '/bin/sh','-c',SETUP,'sandbox-setup',str(root),str(ready_write)],stdin=inp,stdout=out,stderr=err,
                start_new_session=True,close_fds=True,pass_fds=(ready_write,),
                env={'PATH':'/usr/sbin:/usr/bin:/sbin:/bin','LANG':'C.UTF-8'})
            os.close(ready_write)
            try:code=proc.wait(timeout=wall_seconds)
            except subprocess.TimeoutExpired:
                timed_out=True;os.killpg(proc.pid,signal.SIGKILL);proc.wait();code=proc.returncode
        stdout=(base/'stdout').read_bytes()[:256*1024]
        stderr=(base/'stderr').read_bytes()[:256*1024]
        readiness=os.read(ready_read,64);os.close(ready_read)
        status='TIMEOUT' if timed_out else ('OK' if code==0 else 'RUNTIME_ERROR')
        if readiness!=b'READY\n':status='INFRA_ERROR'
        return {'status':status,'returncode':code,'stdout':stdout.decode(errors='replace'),
                'stderr':stderr.decode(errors='replace'),'wall_seconds':time.monotonic()-began,
                'scope':'Python3.10 stdlib only; namespace/capability/seccomp limits; no execution of downloaded tasks by this call unless explicitly supplied.'}
