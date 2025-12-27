from training.data_generation import GameDataGenerator

gen = GameDataGenerator()
samples = gen.generate_optimal_games(10)

print(len(samples))
print(samples[0].board_state)
print(samples[0].policy_target)
print(samples[0].value_target)
