from reporting.metrics import ExperimentMetrics
from reporting.report_builder import ReportBuilder

builder = ReportBuilder()

metric = ExperimentMetrics(

    round_number=1,

    client_id=0,

    device_name="Laptop",

    device_type="Laptop",

    loss=0.41,

    accuracy=0.91,

    cpu_percent=17.3,

    memory_percent=54.2,

    training_time=19.8,

    bytes_sent=40000,

    bytes_received=55000,

    timestamp="2026-07-02 11:00:00",

)

builder.save(metric)

print("Report generated successfully.")