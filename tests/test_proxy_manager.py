from proxy.proxy_manager import ProxyManager

manager = ProxyManager()

# Register three clients

manager.register_proxy(0)
manager.register_proxy(1)
manager.register_proxy(2)

print()

print("Total Proxies:", manager.total_proxies())

print()

proxy0 = manager.get_proxy(0)

proxy0.connect()

proxy0.send("Fashion-MNIST Parameters")

proxy0.receive("Updated Global Model")

proxy0.disconnect()

print()

stats = manager.get_all_statistics()

for client, values in stats.items():

    print(f"Client {client}")

    for key, value in values.items():

        print(f"   {key}: {value}")

    print()

manager.reset_all()

print("All proxy statistics reset.")