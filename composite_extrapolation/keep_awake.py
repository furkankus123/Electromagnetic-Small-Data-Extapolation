"""
Keeps Windows from idle-sleeping while a process runs (the same request video players make;
no power setting is changed). Ends by itself when that process ends.

  py -3.12 keep_awake.py <pid>
"""
import ctypes
import sys
import time

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
PROCESS_QUERY_LIMITED_INFORMATION, STILL_ACTIVE = 0x1000, 259


def alive(pid: int) -> bool:
    k = ctypes.windll.kernel32
    h = k.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return bool(ok) and code.value == STILL_ACTIVE


def main():
    pid = int(sys.argv[1])
    k = ctypes.windll.kernel32
    while alive(pid):
        k.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        time.sleep(60)
    k.SetThreadExecutionState(ES_CONTINUOUS)


if __name__ == "__main__":
    main()
