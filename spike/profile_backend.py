import cProfile, pstats
from introspect.sim.metadrive_backend import MetaDriveBackend, MetaDriveConfig
sim = MetaDriveBackend(MetaDriveConfig(traffic_density=0.3)); sim.reset(100)
for _ in range(10): sim.step()
cProfile.run("for _ in range(60): sim.step()", "spike/out/prof")
sim.close()
pstats.Stats("spike/out/prof").sort_stats("cumulative").print_stats(18)
