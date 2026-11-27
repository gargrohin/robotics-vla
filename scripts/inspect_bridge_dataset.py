"""
Script to inspect the BridgeData V2 LeRobot dataset structure.
This helps us understand what keys and shapes are available for creating training configs.
"""

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata


def main():
    repo_id = "IPEC-COMMUNITY/bridge_orig_lerobot"

    print(f"Loading metadata for {repo_id}...")
    metadata = LeRobotDatasetMetadata(repo_id)

    print("\n" + "="*60)
    print("DATASET METADATA")
    print("="*60)
    print(f"FPS: {metadata.fps}")
    print(f"Robot type: {metadata.robot_type}")
    print(f"Total episodes: {metadata.total_episodes}")
    print(f"Total frames: {metadata.total_frames}")

    print("\n" + "="*60)
    print("FEATURES (keys and shapes)")
    print("="*60)
    for key, value in metadata.features.items():
        print(f"  {key}: {value}")

    print("\n" + "="*60)
    print("TASKS (first 10)")
    print("="*60)
    if hasattr(metadata, 'tasks') and metadata.tasks:
        for i, task in enumerate(list(metadata.tasks.values())[:10]):
            print(f"  {i}: {task}")
    else:
        print("  No task info available")

    # Load a small sample to see actual data
    print("\n" + "="*60)
    print("LOADING SAMPLE DATA...")
    print("="*60)

    dataset = LeRobotDataset(repo_id)
    sample = dataset[0]

    print("\nSample keys and shapes:")
    for key, value in sample.items():
        if hasattr(value, 'shape'):
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
        elif hasattr(value, '__len__') and not isinstance(value, str):
            print(f"  {key}: len={len(value)}, type={type(value).__name__}")
        else:
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
