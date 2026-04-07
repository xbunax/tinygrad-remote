#!/usr/bin/env python3
"""
Mock GPU server for testing the tinygrad remote GPU protocol on any platform.
Simulates a single NVIDIA GPU (vendor=0x10DE, device=0x2684 / RTX 4090) backed
by plain Python bytearray buffers — no real hardware required.

Usage:
  uv run --no-project python extra/remote/serve_mock.py [port]

Mac/Linux client test:
  REMOTE=127.0.0.1:6667 python extra/remote/bench.py
"""
import struct, socket, sys, ctypes
from tinygrad.runtime.support.system import RemoteCmd
from tinygrad.helpers import DEBUG

# ── Mock device constants ─────────────────────────────────────────────────────

MOCK_VENDOR   = 0x10DE          # NVIDIA
MOCK_DEVICE   = 0x2684          # RTX 4090
MOCK_BAR_SIZE = 256 << 20       # 256 MB BAR0 (control registers)
MOCK_VRAM     = 24 << 30        # 24 GB VRAM (BAR1)

# ── MockMMIOView ──────────────────────────────────────────────────────────────

class MockMMIOView:
  """Bytearray-backed MMIO region."""
  def __init__(self, size: int, data: bytearray | None = None):
    self._buf = data if data is not None else bytearray(size)

  def __len__(self): return len(self._buf)

  def view(self, offset: int = 0, size: int | None = None, fmt: str = 'B') -> 'MockMMIOView':
    end = offset + (size or (len(self._buf) - offset))
    return MockMMIOView(0, self._buf[offset:end])

  def __getitem__(self, index):
    if isinstance(index, slice): return bytes(self._buf[index])
    return self._buf[index]

  def __setitem__(self, index, val):
    if isinstance(index, slice): self._buf[index] = bytes(val)
    else: self._buf[index] = val

# ── MockPCIDevice ─────────────────────────────────────────────────────────────

class MockPCIDevice:
  """Simulated PCI device backed by bytearrays."""

  def __init__(self, devpref: str, pcibus: str):
    self.pcibus = pcibus
    self._cfg    = bytearray(256)
    self._bars   = {}
    # Populate minimal PCI config header
    struct.pack_into('<HH', self._cfg, 0, MOCK_VENDOR, MOCK_DEVICE)
    if DEBUG >= 1: print(f"MockPCIDevice: opened {pcibus}")

  def read_config(self, offset: int, size: int) -> int:
    return int.from_bytes(self._cfg[offset:offset+size], 'little')

  def write_config(self, offset: int, value: int, size: int):
    self._cfg[offset:offset+size] = value.to_bytes(size, 'little')

  def bar_info(self, bar_idx: int) -> tuple[int, int]:
    sizes = {0: MOCK_BAR_SIZE, 1: MOCK_VRAM}
    return (0, sizes.get(bar_idx, 4096))

  def map_bar(self, bar: int, off: int = 0, addr: int = 0, size: int | None = None, fmt: str = 'B') -> MockMMIOView:
    if bar not in self._bars:
      self._bars[bar] = MockMMIOView(self.bar_info(bar)[1])
    return self._bars[bar]

  def resize_bar(self, bar_idx: int): pass

  def alloc_sysmem(self, size: int, vaddr: int = 0, contiguous: bool = False) -> tuple[MockMMIOView, list[int]]:
    page = 0x1000
    size = (size + page - 1) & ~(page - 1)
    view = MockMMIOView(size)
    # Return fake physical addresses (sequential pages starting at 0x100000)
    paddrs = [0x100000 + i * page for i in range(size // page)]
    return view, paddrs

  def reset(self):
    if DEBUG >= 1: print(f"MockPCIDevice: reset {self.pcibus}")

# ── Device list ───────────────────────────────────────────────────────────────

def mock_list_devices(vendor: int, devices: tuple, base_class=None) -> list[tuple]:
  if vendor != MOCK_VENDOR: return []
  for mask, devlist in devices:
    if (MOCK_DEVICE & mask) in devlist:
      return [(MockPCIDevice, "mock:0:0.0")]
  return []

# ── Server (identical protocol to serve.py) ───────────────────────────────────

def resp(resp0=0, resp1=0, status=0): return struct.pack('<BQQ', status, resp0, resp1)
def resp_err(msg): return struct.pack('<BQQ', 1, len(err:=msg.encode()), 0) + err

discovered_devices: list = []
opened_devices: dict[int, MockPCIDevice] = {}
mapped_bars: dict[tuple[int, int], MockMMIOView] = {}
sysmem_allocs: list[tuple] = []

def handle(conn: socket.socket, cmd: int, dev_id: int, bar: int, arg0: int, arg1: int, arg2: int):
  if cmd == RemoteCmd.PING:
    return conn.sendall(resp())

  if cmd == RemoteCmd.PROBE:
    payload = conn.recv(arg1, socket.MSG_WAITALL) if arg1 > 0 else b""
    filter_devices: dict[int, list[int]] = {}
    for i in range(0, len(payload), 8):
      mask, dev = struct.unpack('<II', payload[i:i+8])
      filter_devices.setdefault(mask, []).append(dev)
    devs = mock_list_devices(arg2, tuple([(x, tuple(y)) for x, y in filter_devices.items()]))
    for p in devs:
      if p not in discovered_devices: discovered_devices.append(p)
    data = "\n".join(f"{p[1]}:{discovered_devices.index(p)}" for p in devs).encode()
    return conn.sendall(resp(len(data), len(devs)) + data)

  if dev_id not in opened_devices:
    if dev_id >= len(discovered_devices): raise RuntimeError(f"device {dev_id} not probed")
    cl, pcibus = discovered_devices[dev_id]
    opened_devices[dev_id] = cl("SV", pcibus)
  pci_dev = opened_devices[dev_id]

  if cmd == RemoteCmd.MAP_BAR:
    if (dev_id, bar) not in mapped_bars: mapped_bars[(dev_id, bar)] = pci_dev.map_bar(bar)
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
    if arg0 % 4 == 0 and arg1 == 4:
      val = struct.unpack_from('<I', bar_view._buf, arg0)[0]
      conn.sendall(resp(arg1) + struct.pack('<I', val))
    else:
      conn.sendall(resp(arg1) + bytes(bar_view[arg0:arg0+arg1]))
  elif cmd == RemoteCmd.MMIO_WRITE:
    data = conn.recv(arg1, socket.MSG_WAITALL)
    bar_view = mapped_bars[(dev_id, bar)]
    bar_view[arg0:arg0+arg1] = data
  elif cmd == RemoteCmd.MAP_SYSMEM:
    memview, paddrs = pci_dev.alloc_sysmem(arg0, contiguous=bool(arg1))
    sysmem_allocs.append((memview, paddrs))
    paddrs_bytes = struct.pack(f'<{len(paddrs)}Q', *paddrs)
    conn.sendall(resp(len(paddrs_bytes), len(sysmem_allocs) - 1) + paddrs_bytes)
  elif cmd == RemoteCmd.SYSMEM_READ:
    conn.sendall(resp(arg1) + bytes(sysmem_allocs[bar][0][arg0:arg0+arg1]))
  elif cmd == RemoteCmd.SYSMEM_WRITE:
    sysmem_allocs[bar][0][arg0:arg0+arg1] = conn.recv(arg1, socket.MSG_WAITALL)
  elif cmd == RemoteCmd.MAP_SYSMEM_FD:
    raise RuntimeError("MAP_SYSMEM_FD not supported in mock server; use MAP_SYSMEM")
  else:
    raise RuntimeError(f"unknown command {cmd}")

def serve(conn: socket.socket):
  REQ = '<BIIQQQ'
  while True:
    hdr = conn.recv(struct.calcsize(REQ), socket.MSG_WAITALL)
    if len(hdr) < struct.calcsize(REQ): raise ConnectionError("client disconnected")
    cmd, dev_id, bar, arg0, arg1, arg2 = struct.unpack(REQ, hdr)
    if DEBUG >= 4: print(f"cmd={RemoteCmd(cmd).name} dev={dev_id} bar={bar} arg0={arg0:#x} arg1={arg1:#x} arg2={arg2:#x}")
    try: handle(conn, cmd, dev_id, bar, arg0, arg1, arg2)
    except ConnectionError: raise
    except Exception as e:
      if cmd in {RemoteCmd.MMIO_WRITE, RemoteCmd.SYSMEM_WRITE}: raise ConnectionError(f"write failed: {e}")
      print(f"ERROR: {e}")
      conn.sendall(resp_err(str(e)))

if __name__ == "__main__":
  port = int(sys.argv[1]) if len(sys.argv) > 1 else 6667
  server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  server.bind(("127.0.0.1", port))
  server.listen(1)
  print(f"mock GPU server listening on 127.0.0.1:{port}")
  print(f"  simulated device: NVIDIA RTX 4090 (VEN={MOCK_VENDOR:#06x} DEV={MOCK_DEVICE:#06x})")
  print(f"  test with: REMOTE=127.0.0.1:{port} python extra/remote/bench.py")
  while True:
    conn, addr = server.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for bt in [socket.SO_SNDBUF, socket.SO_RCVBUF]: conn.setsockopt(socket.SOL_SOCKET, bt, 64 << 20)
    print(f"connected: {addr}")
    try: serve(conn)
    except ConnectionError: print("disconnected")
