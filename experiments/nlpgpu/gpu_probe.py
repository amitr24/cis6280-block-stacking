"""Map each Slurm-allocated CUDA device to its EGL device by GPU UUID, and test-render on it.

Why: on this cluster Slurm hides other jobs' GPUs from CUDA (the job sees 0..N-1), but NVIDIA's EGL
still lists every GPU on the node (plus Mesa's software renderer), and only the allocated ones can be
opened. The official init_worker uses the same number g for CUDA_VISIBLE_DEVICES and
MUJOCO_EGL_DEVICE_ID, which is only right when the two lists happen to line up. This finds the EGL
index of each allocated card (EGL_EXT_device_persistent_id gives the same UUID CUDA reports),
renders a MuJoCo frame there, and prints  EGL_MAP {"<cuda id>": <egl id>, ...}  for init_worker.
Exits 1 if any allocated GPU has no working NVIDIA EGL device.
"""
import ctypes, json, os, subprocess, sys, uuid

def egl_uuids():
    L = ctypes.CDLL('libEGL.so.1')
    L.eglGetProcAddress.restype = ctypes.c_void_p; L.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    fn = lambda name, *sig: ctypes.CFUNCTYPE(*sig)(L.eglGetProcAddress(name))
    QD = fn(b'eglQueryDevicesEXT', ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int))
    QS = fn(b'eglQueryDeviceStringEXT', ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)
    QB = fn(b'eglQueryDeviceBinaryEXT', ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))
    devs = (ctypes.c_void_p * 32)(); n = ctypes.c_int(); QD(32, devs, ctypes.byref(n))
    out = []
    for k in range(n.value):
        ext = (QS(devs[k], 0x3055) or b'').decode()            # EGL_EXTENSIONS
        u = None
        if 'EGL_EXT_device_persistent_id' in ext:
            buf = (ctypes.c_ubyte * 16)(); size = ctypes.c_int()
            if QB(devs[k], 0x335C, 16, buf, ctypes.byref(size)) and size.value == 16:  # EGL_DEVICE_UUID_EXT
                u = str(uuid.UUID(bytes=bytes(buf)))
        out.append(dict(egl=k, uuid=u, software='EGL_MESA_device_software' in ext))
    return out

def child_render(k):
    os.environ.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', MUJOCO_EGL_DEVICE_ID=str(k))
    import mujoco
    from OpenGL import GL
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 2"/><geom size=".1"/></worldbody></mujoco>')
    r = mujoco.Renderer(m, 64, 64); d = mujoco.MjData(m); mujoco.mj_forward(m, d); r.update_scene(d)
    print(json.dumps(dict(render_mean=float(r.render().mean()), gl_renderer=GL.glGetString(GL.GL_RENDERER).decode())))

def child_cuda(g):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(g)
    import torch
    p = torch.cuda.get_device_properties(0)
    print(json.dumps(dict(name=p.name, uuid=str(p.uuid).replace('GPU-', ''))))

def run(mode, k):
    r = subprocess.run([sys.executable, __file__, mode, str(k)], capture_output=True, text=True, timeout=300)
    try: return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception: return dict(error=(r.stderr or r.stdout).strip().splitlines()[-1:])

if __name__ == '__main__':
    if len(sys.argv) == 3:
        {'render': child_render, 'cuda': child_cuda}[sys.argv[1]](int(sys.argv[2])); sys.exit()
    ids = [x.strip() for x in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if x.strip()]
    print('SLURM CUDA_VISIBLE_DEVICES =', ','.join(ids) or '(unset)', flush=True)
    print(subprocess.run(['nvidia-smi', '--query-gpu=index,name,pci.bus_id,uuid', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout.rstrip())
    egl = egl_uuids()
    for e in egl: print('EGL device', e)
    mapping, ok = {}, bool(ids)
    for g in ids:
        c = run('cuda', g)
        hit = [e['egl'] for e in egl if e['uuid'] and e['uuid'] == c.get('uuid')]
        if len(hit) != 1:
            ok = False; print(f'cuda {g} {c}: no unique EGL device with this UUID -> FAIL'); continue
        r = run('render', hit[0])
        good = 'NVIDIA' in r.get('gl_renderer', '') and 'error' not in r
        ok &= good; mapping[g] = hit[0]
        print(f'cuda {g} ({c.get("name")}, {c.get("uuid")}) -> EGL {hit[0]}: {r} -> {"OK" if good else "FAIL"}')
    print('EGL_MAP', json.dumps(mapping))
    print('PROBE', 'OK' if ok else 'FAILED', flush=True)
    sys.exit(0 if ok else 1)
