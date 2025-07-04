import json
import matplotlib.pyplot as plt
import pandas as pd

# Load training history
with open('sentiment_model_entry_level/checkpoint-5/trainer_state.json', 'r') as f:
    trainer_state = json.load(f)

# Extract training metrics
log_history = trainer_state['log_history']

# Separate training and evaluation metrics
train_metrics = []
eval_metrics = []

for entry in log_history:
    if 'loss' in entry:  # Training step
        train_metrics.append({
            'epoch': entry['epoch'],
            'loss': entry['loss'],
            'learning_rate': entry['learning_rate'],
            'grad_norm': entry['grad_norm']
        })
    if 'eval_loss' in entry:  # Evaluation step
        eval_metrics.append({
            'epoch': entry['epoch'],
            'eval_loss': entry['eval_loss'],
            'eval_runtime': entry['eval_runtime']
        })

# Convert to DataFrames
train_df = pd.DataFrame(train_metrics)
eval_df = pd.DataFrame(eval_metrics)

print("🔹 TRAINING EVALUATION SUMMARY")
print("=" * 50)
print(f"Total Epochs: {trainer_state['epoch']}")
print(f"Best Validation Loss: {trainer_state['best_metric']:.4f}")
print(f"Best Checkpoint: {trainer_state['best_model_checkpoint']}")
print(f"Total Training Steps: {trainer_state['global_step']}")

print("\n🔹 LOSS PROGRESSION:")
print("-" * 30)
for i, (train_row, eval_row) in enumerate(zip(train_df.iterrows(), eval_df.iterrows())):
    train_data = train_row[1]
    eval_data = eval_row[1]
    improvement = ""
    if i > 0:
        prev_eval_loss = eval_df.iloc[i-1]['eval_loss']
        if eval_data['eval_loss'] < prev_eval_loss:
            improvement = "📈 Improved!"
        else:
            improvement = "📉 Slightly worse"
    
    print(f"Epoch {int(train_data['epoch'])}: Train Loss: {train_data['loss']:.4f} | "
          f"Val Loss: {eval_data['eval_loss']:.4f} {improvement}")

print("\n🔹 LEARNING RATE SCHEDULE:")
print("-" * 30)
for _, row in train_df.iterrows():
    print(f"Epoch {int(row['epoch'])}: LR = {row['learning_rate']:.1e}")

print("\n🔹 MODEL PERFORMANCE ANALYSIS:")
print("-" * 40)
initial_loss = eval_df.iloc[0]['eval_loss']
final_loss = eval_df.iloc[-1]['eval_loss']
improvement = initial_loss - final_loss
improvement_pct = (improvement / initial_loss) * 100

print(f"nitial Validation Loss: {initial_loss:.4f}")
print(f"Final Validation Loss: {final_loss:.4f}")
print(f"Total Improvement: {improvement:.4f} ({improvement_pct:.1f}%)")

if improvement > 0:
    print("✅ Model successfully learned and improved!")
else:
    print("⚠️ Model may need more training or parameter tuning")

# Create a simple plot if matplotlib is available
try:
    plt.figure(figsize=(12, 4))
    
    # Plot 1: Loss curves
    plt.subplot(1, 2, 1)
    plt.plot(train_df['epoch'], train_df['loss'], 'b-', label='Training Loss', marker='o')
    plt.plot(eval_df['epoch'], eval_df['eval_loss'], 'r-', label='Validation Loss', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training & Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Learning rate schedule
    plt.subplot(1, 2, 2)
    plt.plot(train_df['epoch'], train_df['learning_rate'], 'g-', label='Learning Rate', marker='^')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    plt.tight_layout()
    plt.savefig('sentiment_model_entry_level/training_evaluation.png', dpi=150, bbox_inches='tight')
    print(f"\nTraining plots saved to: sentiment_model_entry_level/training_evaluation.png")
    
except ImportError:
    print("\nInstall matplotlib to generate training plots: pip install matplotlib")
