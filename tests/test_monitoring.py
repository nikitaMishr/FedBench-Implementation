from monitoring.performance_monitor import PerformanceMonitor
from monitoring.collector import MetricsCollector

# Start monitoring
PerformanceMonitor.start()

# Simulate training
import time
time.sleep(2)

# Stop monitoring
PerformanceMonitor.stop()

# Collect metrics
metrics = MetricsCollector.collect()

print("\nCollected Metrics:\n")

for key, value in metrics.items():
    print(f"{key} : {value}")