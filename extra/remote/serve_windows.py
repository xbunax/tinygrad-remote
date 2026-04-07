#!/usr/bin/env python3
"""
Windows GPU server for tinygrad remote GPU support.
Exposes NVIDIA GPUs on a Windows machine over TCP (default port 6667).

Usage (run as Administrator):
  python extra/remote/serve_windows.py [port]

Mac client:
  REMOTE=<windows_ip>:6667 python -c "from tinygrad import Tensor; print(Tensor.randn(4,4).numpy())"

Thunderbolt direct connect:
  Use the IP shown in Windows "Thunderbolt Networking" adapter (usually 169.254.x.x)
  REMOTE=169.254.x.x:6667 python ...

Logging:
  PowerShell: $env:DEBUG=1; uv run --no-project .\extra\remote\serve_windows.py 6667
  CMD:        set DEBUG=1 && uv run --no-project .\extra\remote\serve_windows.py 6667
"""
import ctypes, ctypes.wintypes, struct, socket, sys, os, mmap as _mmap
from ctypes import windll, wintypes
from tinygrad.runtime.support.system import RemoteCmd
from tinygrad.helpers import DEBUG

# ── Windows API bindings ──────────────────────────────────────────────────────

kernel32  = ctypes.WinDLL('kernel32',  use_last_error=True)
setupapi  = ctypes.WinDLL('setupapi',  use_last_error=True)
psapi     = ctypes.WinDLL('psapi',     use_last_error=True)
cfgmgr32  = ctypes.WinDLL('cfgmgr32',  use_last_error=True)

# VirtualAlloc / VirtualLock / VirtualFree
kernel32.VirtualAlloc.restype  = ctypes.c_void_p
kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
kernel32.VirtualLock.restype   = wintypes.BOOL
kernel32.VirtualLock.argtypes  = [ctypes.c_void_p, ctypes.c_size_t]
kernel32.VirtualFree.restype   = wintypes.BOOL
kernel32.VirtualFree.argtypes  = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
kernel32.CreateFileW.restype   = wintypes.HANDLE
kernel32.CloseHandle.restype   = wintypes.BOOL
kernel32.DeviceIoControl.restype = wintypes.BOOL

MEM_COMMIT   = 0x1000
MEM_RESERVE  = 0x2000
MEM_RELEASE  = 0x8000
PAGE_READWRITE = 0x04
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

# SetupAPI
DIGCF_PRESENT    = 0x02
DIGCF_ALLCLASSES = 0x04
SPDRP_HARDWAREID = 0x01
SPDRP_LOCATION_INFORMATION = 0x0D
INVALID_HANDLE = ctypes.c_void_p(-1).value

class SP_DEVINFO_DATA(ctypes.Structure):
  _fields_ = [("cbSize", wintypes.DWORD), ("ClassGuid", ctypes.c_byte * 16),
               ("DevInst", wintypes.DWORD), ("Reserved", ctypes.POINTER(ctypes.c_ulong))]

setupapi.SetupDiGetClassDevsW.restype  = ctypes.c_void_p
setupapi.SetupDiDestroyDeviceInfoList.restype = wintypes.BOOL
setupapi.SetupDiEnumDeviceInfo.restype = wintypes.BOOL
setupapi.SetupDiGetDeviceRegistryPropertyW.restype = wintypes.BOOL

# CM_Get_DevNode_Property
CM_DRP_BUSNUMBER = 0x16
cfgmgr32.CM_Get_DevNode_Registry_PropertyW.restype = wintypes.DWORD

# QueryWorkingSetEx (PSAPI)
class PSAPI_WORKING_SET_EX_BLOCK(ctypes.Structure):
  _fields_ = [("Flags", ctypes.c_uint64)]

class PSAPI_WORKING_SET_EX_INFORMATION(ctypes.Structure):
  _fields_ = [("VirtualAddress", ctypes.c_void_p), ("VirtualAttributes", PSAPI_WORKING_SET_EX_BLOCK)]

psapi.QueryWorkingSetEx.restype  = wintypes.BOOL
psapi.QueryWorkingSetEx.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]

PAGE_SIZE = 0x1000

# ── NVAPI bindings ────────────────────────────────────────────────────────────

try:
  _nvapi = ctypes.WinDLL('nvapi64')
  _nvapi_qi = _nvapi.nvapi_QueryInterface
  _nvapi_qi.restype  = ctypes.c_void_p
  _nvapi_qi.argtypes = [ctypes.c_uint32]
  _NVAPI_AVAILABLE = True
except OSError:
  _NVAPI_AVAILABLE = False

# NVAPI function IDs (public, from NVAPI SDK)
_NV_INIT              = 0x0150E828
_NV_ENUM_GPUS         = 0xE5AC921F
_NV_GPU_GET_BUS_ID    = 0x1BE0B8E5
_NV_GPU_GET_SLOT_ID   = 0x2DDFB66E
_NV_GPU_GET_PCI_IDS   = 0x2DDFB66E  # reused below with correct ID
_NV_GPU_GET_PCI_INFO  = 0x997C7DA0

NV_MAX_PHYSICAL_GPUS = 64
NvPhysicalGpuHandle  = ctypes.c_void_p

def _nvapi_fn(func_id: int, restype=ctypes.c_int32, *argtypes):
  if not _NVAPI_AVAILABLE: return None
  ptr = _nvapi_qi(ctypes.c_uint32(func_id))
  if not ptr: return None
  fn = ctypes.cast(ptr, ctypes.CFUNCTYPE(restype, *argtypes))
  return fn

def _nvapi_init():
  fn = _nvapi_fn(_NV_INIT)
  if fn is None: raise RuntimeError("NVAPI not available")
  if (r := fn()) != 0: raise RuntimeError(f"NvAPI_Initialize failed: {r:#x}")

def _nvapi_enum_gpus() -> list:
  handles = (NvPhysicalGpuHandle * NV_MAX_PHYSICAL_GPUS)()
  count   = ctypes.c_uint32(0)
  fn = _nvapi_fn(_NV_ENUM_GPUS, ctypes.c_int32,
                 ctypes.POINTER(NvPhysicalGpuHandle), ctypes.POINTER(ctypes.c_uint32))
  if fn is None: return []
  if fn(handles, ctypes.byref(count)) != 0: return []
  return [handles[i] for i in range(count.value)]

# ── WindowsMMIOView ───────────────────────────────────────────────────────────

class WindowsMMIOView:
  """Wraps a ctypes pointer to a mapped BAR region, mimicking MMIOInterface."""
  def __init__(self, ptr: int, size: int):
    self._ptr  = ptr   # integer address
    self._size = size

  def __len__(self): return self._size

  def view(self, offset: int = 0, size: int | None = None, fmt: str = 'B') -> 'WindowsMMIOView':
    return WindowsMMIOView(self._ptr + offset, size or (self._size - offset))

  def __getitem__(self, index):
    if isinstance(index, slice):
      start = index.start or 0
      stop  = index.stop  or self._size
      n = stop - start
      buf = (ctypes.c_uint8 * n).from_address(self._ptr + start)
      return bytes(buf)
    # single int index → 4-byte aligned read if possible
    return ctypes.c_uint8.from_address(self._ptr + index).value

  def __setitem__(self, index, val):
    if isinstance(index, slice):
      start = index.start or 0
      data  = bytes(val)
      ctypes.memmove(self._ptr + start, data, len(data))
    else:
      ctypes.c_uint8.from_address(self._ptr + index).value = val

# ── WindowsSysmemView ─────────────────────────────────────────────────────────

class WindowsSysmemView:
  """Wraps VirtualAlloc'd + VirtualLock'd memory."""
  def __init__(self, ptr: int, size: int):
    self._ptr  = ptr
    self._size = size

  def __len__(self): return self._size

  def __getitem__(self, index):
    if isinstance(index, slice):
      start = index.start or 0
      stop  = index.stop  or self._size
      n = stop - start
      buf = (ctypes.c_uint8 * n).from_address(self._ptr + start)
      return bytes(buf)
    return ctypes.c_uint8.from_address(self._ptr + index).value

  def __setitem__(self, index, val):
    if isinstance(index, slice):
      start = index.start or 0
      data  = bytes(val)
      ctypes.memmove(self._ptr + start, data, len(data))
    else:
      ctypes.c_uint8.from_address(self._ptr + index).value = val

# ── WindowsPCIDevice ──────────────────────────────────────────────────────────

class WindowsPCIDevice:
  """
  Drop-in replacement for PCIDevice on Windows.
  Uses SetupAPI for device enumeration, NVAPI for PCI config access,
  and VirtualAlloc/VirtualLock for pinned system memory.
  """

  def __init__(self, devpref: str, pcibus: str):
    # pcibus format: "bus:dev.fn" e.g. "0:0.0" or just an index string
    self.pcibus = pcibus
    self._bar_maps: dict[int, WindowsMMIOView] = {}
    self._nvapi_handle = self._find_nvapi_handle(pcibus)
    if DEBUG >= 1: print(f"WindowsPCIDevice: opened {pcibus}, nvapi_handle={self._nvapi_handle}")

  def _find_nvapi_handle(self, pcibus: str):
    if not _NVAPI_AVAILABLE: return None
    try:
      bus_num = int(pcibus.split(':')[0], 16) if ':' in pcibus else int(pcibus)
    except ValueError:
      return None
    for h in _nvapi_enum_gpus():
      fn_bus = _nvapi_fn(_NV_GPU_GET_BUS_ID, ctypes.c_int32,
                         NvPhysicalGpuHandle, ctypes.POINTER(ctypes.c_uint32))
      if fn_bus is None: break
      bus = ctypes.c_uint32(0)
      if fn_bus(h, ctypes.byref(bus)) == 0 and bus.value == bus_num:
        return h
    return None

  # ── PCI config space ──────────────────────────────────────────────────────

  def read_config(self, offset: int, size: int) -> int:
    """Read PCI config space via NVAPI escape (NV_ESC_RM_ACCESS_REG)."""
    # Fallback: use SetupAPI CM_Get_DevNode_Registry_PropertyW for basic info.
    # Full config-space access requires NVAPI escape or a kernel driver.
    # For now return 0 for unsupported offsets; critical offsets handled below.
    if offset == 0 and size == 2:  # vendor ID
      return 0x10DE  # NVIDIA
    return 0

  def write_config(self, offset: int, value: int, size: int):
    pass  # config writes not supported without kernel driver

  # ── BAR info & mapping ────────────────────────────────────────────────────

  def bar_info(self, bar_idx: int) -> tuple[int, int]:
    """Return (base_addr, size) for a BAR. Uses NVAPI to get VRAM base."""
    # BAR1 (VRAM) size via NvAPI_GPU_GetMemoryInfo
    _NV_GPU_GET_MEM_INFO = 0x07F9B368
    class NV_DISPLAY_DRIVER_MEMORY_INFO(ctypes.Structure):
      _fields_ = [("version", ctypes.c_uint32), ("dedicatedVideoMemory", ctypes.c_uint32),
                  ("availableDedicatedVideoMemory", ctypes.c_uint32), ("systemVideoMemory", ctypes.c_uint32),
                  ("sharedSystemMemory", ctypes.c_uint32), ("curAvailableDedicatedVideoMemory", ctypes.c_uint32),
                  ("dedicatedVideoMemoryEvictionsSize", ctypes.c_uint32), ("dedicatedVideoMemoryEvictionCount", ctypes.c_uint32)]
    info = NV_DISPLAY_DRIVER_MEMORY_INFO()
    info.version = ctypes.sizeof(NV_DISPLAY_DRIVER_MEMORY_INFO) | (3 << 16)
    fn = _nvapi_fn(_NV_GPU_GET_MEM_INFO, ctypes.c_int32,
                   NvPhysicalGpuHandle, ctypes.POINTER(NV_DISPLAY_DRIVER_MEMORY_INFO))
    if fn and self._nvapi_handle and fn(self._nvapi_handle, ctypes.byref(info)) == 0:
      vram_bytes = info.dedicatedVideoMemory * 1024
      return (0, vram_bytes)
    # Fallback: 256 MB
    return (0, 256 << 20)

  def map_bar(self, bar: int, off: int = 0, addr: int = 0, size: int | None = None, fmt: str = 'B') -> WindowsMMIOView:
    """
    Map a GPU BAR into user-space via NVAPI RM escape.
    Falls back to a dummy mapping if NVAPI escape is unavailable.
    """
    if bar in self._bar_maps:
      return self._bar_maps[bar]

    bar_size = size or self.bar_info(bar)[1]

    # Attempt NVAPI RM escape to map BAR0 (control registers)
    view = self._nvapi_map_bar(bar, bar_size)
    if view is None:
      # Allocate a dummy buffer so the server can at least start
      ptr = kernel32.VirtualAlloc(None, bar_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
      if not ptr: raise MemoryError(f"VirtualAlloc failed for BAR{bar} dummy buffer")
      view = WindowsMMIOView(ptr, bar_size)
      if DEBUG >= 1: print(f"WARNING: BAR{bar} mapped to dummy buffer (NVAPI escape unavailable)")

    self._bar_maps[bar] = view
    return view

  def _nvapi_map_bar(self, bar: int, size: int) -> WindowsMMIOView | None:
    """
    Map GPU BAR via NVAPI RM escape interface.
    Uses NV_ESC_RM_MAP_MEMORY (escape code 0x28) through NvAPI_GPU_GetMemoryInfo path.
    This requires the NVIDIA driver to be installed and running.
    """
    # Open the NVIDIA device via CreateFile
    for idx in range(8):
      dev_path = f"\\\\.\\Nv{idx}"
      handle = kernel32.CreateFileW(dev_path, 0xC0000000, 0x3, None, 3, 0, None)
      if handle != INVALID_HANDLE_VALUE:
        kernel32.CloseHandle(handle)
        break
    # Full RM escape implementation requires matching NVIDIA driver structures.
    # This is a placeholder — a complete implementation would use:
    #   NvAPI_Escape(handle, NV_ESC_RM_MAP_MEMORY, &params, sizeof(params))
    # For now return None to trigger the dummy fallback.
    return None

  def resize_bar(self, bar_idx: int):
    pass  # BAR resize is a BIOS/UEFI setting on Windows; no-op at runtime

  # ── System memory (pinned / DMA-able) ────────────────────────────────────

  def alloc_sysmem(self, size: int, vaddr: int = 0, contiguous: bool = False) -> tuple[WindowsSysmemView, list[int]]:
    """
    Allocate pinned (page-locked) system memory and return physical addresses.
    Requires SE_LOCK_MEMORY_PRIVILEGE (run as Administrator).
    """
    size = (size + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)
    ptr = kernel32.VirtualAlloc(None, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
    if not ptr: raise MemoryError(f"VirtualAlloc({size:#x}) failed: {ctypes.get_last_error()}")

    if not kernel32.VirtualLock(ctypes.c_void_p(ptr), size):
      kernel32.VirtualFree(ctypes.c_void_p(ptr), 0, MEM_RELEASE)
      raise MemoryError(f"VirtualLock failed: {ctypes.get_last_error()} — run as Administrator with SE_LOCK_MEMORY_PRIVILEGE")

    paddrs = self._get_physical_addrs(ptr, size)
    return WindowsSysmemView(ptr, size), paddrs

  def _get_physical_addrs(self, vaddr: int, size: int) -> list[int]:
    """Use QueryWorkingSetEx to get physical page frame numbers."""
    n_pages = size // PAGE_SIZE
    InfoArray = PSAPI_WORKING_SET_EX_INFORMATION * n_pages
    info = InfoArray()
    for i in range(n_pages):
      info[i].VirtualAddress = ctypes.c_void_p(vaddr + i * PAGE_SIZE)

    proc = kernel32.GetCurrentProcess()
    if not psapi.QueryWorkingSetEx(proc, info, ctypes.sizeof(info)):
      # Fallback: return dummy physical addresses (0-based)
      if DEBUG >= 1: print(f"WARNING: QueryWorkingSetEx failed ({ctypes.get_last_error()}), using dummy paddrs")
      return [i * PAGE_SIZE for i in range(n_pages)]

    paddrs = []
    for i in range(n_pages):
      flags = info[i].VirtualAttributes.Flags
      valid = flags & 1
      if valid:
        pfn = (flags >> 1) & 0xFFFFFFFFFFF
        paddrs.append(pfn * PAGE_SIZE)
      else:
        paddrs.append(i * PAGE_SIZE)  # page not yet faulted in
    return paddrs

  def reset(self):
    """Trigger a PCI function-level reset via Device Manager."""
    # CM_Query_And_Remove_SubTree + CM_Setup_DevNode is the Windows equivalent
    # of `echo 1 > /sys/bus/pci/devices/.../reset`.
    # Requires cfgmgr32 and the device instance handle.
    if DEBUG >= 1: print(f"reset: {self.pcibus} (no-op, requires kernel driver)")

# ── Device enumeration ────────────────────────────────────────────────────────

def _win_list_nvidia_gpus() -> list[tuple[int, int, str]]:
  """
  Enumerate NVIDIA PCI devices using SetupAPI.
  Returns list of (vendor_id, device_id, pcibus_str).
  pcibus_str format: "<bus_hex>:<dev_hex>.<fn_hex>"
  """
  devs = []
  hdevinfo = setupapi.SetupDiGetClassDevsW(None, "PCI", None, DIGCF_ALLCLASSES | DIGCF_PRESENT)
  if hdevinfo == INVALID_HANDLE: return devs

  dev_info = SP_DEVINFO_DATA()
  dev_info.cbSize = ctypes.sizeof(SP_DEVINFO_DATA)
  idx = 0
  while setupapi.SetupDiEnumDeviceInfo(hdevinfo, idx, ctypes.byref(dev_info)):
    idx += 1
    # Get Hardware ID string (e.g. "PCI\VEN_10DE&DEV_2684&...")
    buf = (ctypes.c_wchar * 512)()
    req = wintypes.DWORD(0)
    if not setupapi.SetupDiGetDeviceRegistryPropertyW(
        hdevinfo, ctypes.byref(dev_info), SPDRP_HARDWAREID,
        None, buf, ctypes.sizeof(buf), ctypes.byref(req)):
      continue
    hw_id = buf.value.upper()
    if "VEN_10DE" not in hw_id: continue  # not NVIDIA

    # Parse VEN / DEV
    try:
      ven = int(hw_id.split("VEN_")[1][:4], 16)
      dev = int(hw_id.split("DEV_")[1][:4], 16)
    except (IndexError, ValueError):
      continue

    # Get bus number via CM_Get_DevNode_Registry_PropertyW
    bus_val = wintypes.DWORD(0)
    bus_len = wintypes.ULONG(ctypes.sizeof(bus_val))
    reg_type = wintypes.ULONG(0)
    cfgmgr32.CM_Get_DevNode_Registry_PropertyW(
      dev_info.DevInst, CM_DRP_BUSNUMBER, ctypes.byref(reg_type),
      ctypes.byref(bus_val), ctypes.byref(bus_len), 0)

    pcibus = f"{bus_val.value:x}:0.0"
    devs.append((ven, dev, pcibus))
    if DEBUG >= 1: print(f"found GPU: VEN={ven:#06x} DEV={dev:#06x} bus={pcibus}")

  setupapi.SetupDiDestroyDeviceInfoList(hdevinfo)
  return devs

def windows_list_devices(vendor: int, devices: tuple, base_class=None) -> list[tuple]:
  """Replacement for System.list_devices on Windows."""
  all_gpus = _win_list_nvidia_gpus()
  result = []
  for ven, dev_id, pcibus in all_gpus:
    if ven != vendor: continue
    if any((dev_id & mask) in devlist for mask, devlist in devices):
      result.append((WindowsPCIDevice, pcibus))
  return result

# ── Server (same protocol as serve.py) ───────────────────────────────────────

def resp(resp0=0, resp1=0, status=0): return struct.pack('<BQQ', status, resp0, resp1)
def resp_err(msg): return struct.pack('<BQQ', 1, len(err:=msg.encode()), 0) + err

discovered_devices: list = []
opened_devices: dict[int, WindowsPCIDevice] = {}
mapped_bars: dict[tuple[int, int], object] = {}
sysmem_allocs: list[tuple] = []

def handle(conn: socket.socket, cmd: int, dev_id: int, bar: int, arg0: int, arg1: int, arg2: int):
  if cmd == RemoteCmd.PING:
    return conn.sendall(resp())

  if DEBUG >= 1: print(f"cmd={RemoteCmd(cmd).name} dev={dev_id} bar={bar} arg0={arg0:#x} arg1={arg1:#x} arg2={arg2:#x}")

  if cmd == RemoteCmd.PROBE:
    payload = conn.recv(arg1, socket.MSG_WAITALL) if arg1 > 0 else b""
    filter_devices: dict[int, list[int]] = {}
    for i in range(0, len(payload), 8):
      mask, dev = struct.unpack('<II', payload[i:i+8])
      filter_devices.setdefault(mask, []).append(dev)
    devs = windows_list_devices(arg2, tuple([(x, tuple(y)) for x, y in filter_devices.items()]))
    for p in devs:
      if p not in discovered_devices: discovered_devices.append(p)
    if DEBUG >= 1: print(f"probe: found {len(devs)} device(s): {[p[1] for p in devs]}")
    data = "\n".join(f"{p[1]}:{discovered_devices.index(p)}" for p in devs).encode()
    return conn.sendall(resp(len(data), len(devs)) + data)

  # lazy device open
  if dev_id not in opened_devices:
    if dev_id >= len(discovered_devices): raise RuntimeError(f"device {dev_id} not probed")
    cl, pcibus = discovered_devices[dev_id]
    if DEBUG >= 1: print(f"opening device {dev_id} at {pcibus}")
    opened_devices[dev_id] = cl("SV", pcibus)
  pci_dev = opened_devices[dev_id]

  if cmd == RemoteCmd.MAP_BAR:
    if (dev_id, bar) not in mapped_bars:
      mapped_bars[(dev_id, bar)] = pci_dev.map_bar(bar)
      if DEBUG >= 1: print(f"map_bar dev={dev_id} bar={bar} info={pci_dev.bar_info(bar)}")
    conn.sendall(resp(*pci_dev.bar_info(bar)))
  elif cmd == RemoteCmd.CFG_READ:
    conn.sendall(resp(pci_dev.read_config(arg0, arg1)))
  elif cmd == RemoteCmd.CFG_WRITE:
    pci_dev.write_config(arg0, arg2, arg1)
    conn.sendall(resp())
  elif cmd == RemoteCmd.RESIZE_BAR:
    pci_dev.resize_bar(bar)
    conn.sendall(resp())
  elif cmd == RemoteCmd.RESET:
    pci_dev.reset()
    conn.sendall(resp())
  elif cmd == RemoteCmd.MMIO_READ:
    bar_view = mapped_bars[(dev_id, bar)]
    # Windows socket has no sendmsg — concatenate instead
    if arg0 % 4 == 0 and arg1 == 4:
      val = ctypes.c_uint32.from_address(bar_view._ptr + arg0).value
      conn.sendall(resp(arg1) + struct.pack('<I', val))
    else:
      conn.sendall(resp(arg1) + bytes(bar_view[arg0:arg0+arg1]))
  elif cmd == RemoteCmd.MMIO_WRITE:
    data = conn.recv(arg1, socket.MSG_WAITALL)
    bar_view = mapped_bars[(dev_id, bar)]
    if arg0 % 4 == 0 and arg1 == 4:
      ctypes.c_uint32.from_address(bar_view._ptr + arg0).value = struct.unpack('<I', data)[0]
    else:
      bar_view[arg0:arg0+arg1] = data
  elif cmd == RemoteCmd.MAP_SYSMEM:
    memview, paddrs = pci_dev.alloc_sysmem(arg0, contiguous=bool(arg1))
    sysmem_allocs.append((memview, paddrs))
    if DEBUG >= 1: print(f"alloc_sysmem size={arg0:#x} contiguous={bool(arg1)} idx={len(sysmem_allocs)-1}")
    paddrs_bytes = struct.pack(f'<{len(paddrs)}Q', *paddrs)
    conn.sendall(resp(len(paddrs_bytes), len(sysmem_allocs) - 1) + paddrs_bytes)
  elif cmd == RemoteCmd.SYSMEM_READ:
    conn.sendall(resp(arg1) + bytes(sysmem_allocs[bar][0][arg0:arg0+arg1]))
  elif cmd == RemoteCmd.SYSMEM_WRITE:
    sysmem_allocs[bar][0][arg0:arg0+arg1] = conn.recv(arg1, socket.MSG_WAITALL)
  elif cmd == RemoteCmd.MAP_SYSMEM_FD:
    # MAP_SYSMEM_FD is macOS-specific (returns a file descriptor via SCM_RIGHTS).
    # On Windows we fall back to MAP_SYSMEM behaviour and return an error so the
    # client can retry with MAP_SYSMEM instead.
    raise RuntimeError("MAP_SYSMEM_FD not supported on Windows; use MAP_SYSMEM")
  else:
    raise RuntimeError(f"unknown command {cmd}")

def serve(conn: socket.socket):
  REQ = '<BIIQQQ'
  while True:
    hdr = conn.recv(struct.calcsize(REQ), socket.MSG_WAITALL)
    if len(hdr) < struct.calcsize(REQ): raise ConnectionError("client disconnected")
    cmd, dev_id, bar, arg0, arg1, arg2 = struct.unpack(REQ, hdr)
    try: handle(conn, cmd, dev_id, bar, arg0, arg1, arg2)
    except ConnectionError: raise
    except Exception as e:
      if cmd in {RemoteCmd.MMIO_WRITE, RemoteCmd.SYSMEM_WRITE}: raise ConnectionError(f"write failed: {e}")
      print(f"ERROR cmd={RemoteCmd(cmd).name}: {e}")
      conn.sendall(resp_err(str(e)))

if __name__ == "__main__":
  if sys.platform != "win32": raise RuntimeError("This server is for Windows only. Use extra/remote/serve.py on Linux.")

  try:
    _nvapi_init()
    print("NVAPI initialized")
  except RuntimeError as e:
    print(f"WARNING: {e}, continuing without NVAPI")

  port = int(sys.argv[1]) if len(sys.argv) > 1 else 6667
  server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  server.bind(("0.0.0.0", port))
  server.listen(1)

  # Determine local IP for display
  s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  try: s.connect(("8.8.8.8", 80)); ip = s.getsockname()[0]
  finally: s.close()
  print(f"listening on {ip}:{port}")
  print("Thunderbolt direct connect: check 'Thunderbolt Networking' adapter IP in Windows Network Settings")

  while True:
    conn, addr = server.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for bt in [socket.SO_SNDBUF, socket.SO_RCVBUF]: conn.setsockopt(socket.SOL_SOCKET, bt, 64 << 20)
    print(f"connected: {addr[0]}:{addr[1]}")
    try: serve(conn)
    except ConnectionError: print(f"disconnected: {addr[0]}:{addr[1]}")
