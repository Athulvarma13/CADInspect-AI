from pathlib import Path

def discover_datasets(root="dataset"):
    root=Path(root)

    required_files=[
        "BG_00.png",
        "FG_00.png",
        "Mask_00_00.bmp",
        "0000.json"
    ]
    datasets={}
    folders=[root]
    folders.extend(
        folder for folder in root.iterdir()
        if folder.is_dir()
    )

    for folder in folders:
        if all(
            (folder/filename).is_file()
            for filename in required_files
        ):
            name=(
                "TestCase1"
                if folder==root
                else folder.name
            )
            datasets[name]=folder
    return datasets        