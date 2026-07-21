from proxy.proxy import FedBenchProxy

proxy = FedBenchProxy()

proxy.connect()

proxy.send("Model Parameters")

proxy.receive("Global Parameters")

proxy.disconnect()

print("\nProxy Statistics\n")

stats = proxy.get_statistics()

for key, value in stats.items():
    print(f"{key} : {value}")