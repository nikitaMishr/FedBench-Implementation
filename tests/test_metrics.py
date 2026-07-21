from reporting.metrics import ExperimentMetrics

metric = ExperimentMetrics(

    round_number=1,

    client_id=0,

    device_name="Laptop",

    device_type="Laptop",

    loss=0.42,

    accuracy=0.88,

    cpu_percent=15.4,

    memory_percent=51.8,

    training_time=21.3,

    bytes_sent=12456,

    bytes_received=98765,

    timestamp="2026-07-02 10:30:00",

)

print(metric)

print()

print(metric.to_dict())