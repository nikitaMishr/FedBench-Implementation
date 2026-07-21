from proxy.communicator import Communicator
import time

comm = Communicator()

comm.connect()

comm.record_sent("Hello Server")

time.sleep(1)

comm.record_received("Hello Client")

comm.start_latency_timer()

time.sleep(0.5)

comm.stop_latency_timer()

comm.disconnect()

print("\nCommunication Statistics:\n")

stats = comm.get_statistics()

for key, value in stats.items():
    print(f"{key} : {value}")