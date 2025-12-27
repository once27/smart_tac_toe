from training.data_generation import (
    GameDataGenerator,
    create_dataloaders
)

gen = GameDataGenerator()
samples = gen.generate_optimal_games(20)

train_loader, val_loader = create_dataloaders(samples, batch_size=16)

batch = next(iter(train_loader))

print(batch["board_state"].shape)    # expected: (16, 9)
print(batch["policy_target"].shape)  # expected: (16, 9)
print(batch["value_target"].shape)   # expected: (16, 1)
