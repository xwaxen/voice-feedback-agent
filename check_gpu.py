import pynvml
import time

pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)

print("GPU Memory Monitor (Press Ctrl+C to stop)")
print("=" * 60)

try:
    while True:
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        used_mb = info.used / 1024 / 1024
        total_mb = info.total / 1024 / 1024
        free_mb = info.free / 1024 / 1024
        percent = (info.used / info.total) * 100
        
        print(f"Used: {used_mb:,.0f} MB / {total_mb:,.0f} MB ({percent:.1f}%) | Free: {free_mb:,.0f} MB", end='\r')
        time.sleep(0.5)
except KeyboardInterrupt:
    print("\n\nMonitoring stopped.")
finally:
    pynvml.nvmlShutdown()
