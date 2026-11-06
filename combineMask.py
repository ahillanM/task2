import cv2
import os
from pathlib import Path

target_roughs_folder = "targets_roughs"
masks_folder = "masks"
targets_folder = "targets"
os.makedirs(targets_folder, exist_ok=True) 

def apply_mask_on_target_roughs(target_roughs_folder, masks_folder, targets_folder):
    target_roughs_dir = Path(target_roughs_folder)
    masks_dir = Path(masks_folder)
    
    if not target_roughs_dir.exists():
        print(f"ERROR: The folder '{target_roughs_folder}' does not exist here!")
        return

    # Grab all image types
    target_roughs_paths = [p for p in target_roughs_dir.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png']]
    
    print(f"Found {len(target_roughs_paths)} images in '{target_roughs_folder}'.")
    
    if len(target_roughs_paths) == 0:
        print("Exiting because no images were found.")
        return
    
    for target_rough_path in target_roughs_paths:
        # Extract just the filename without the extension (e.g., 'image01' from 'image01.png')
        stem = target_rough_path.stem 
        mask_path = None
        
        # Check the masks folder for that filename with any common image extension
        for ext in ['.jpg', '.png', '.jpeg', '.JPG', '.PNG']:
            potential_mask = masks_dir / f"{stem}{ext}"
            if potential_mask.exists():
                mask_path = potential_mask
                break # Found a matching mask, stop checking other extensions
        
        if mask_path is None:
            print(f"Mask does not exist for {target_rough_path.name} (checked .jpg, .png, etc.), skipping.")
            continue
            
        target_rough_image = cv2.imread(str(target_rough_path))
        mask_image = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        
        if target_rough_image is None:
            print(f"Failed to load image: {target_rough_path.name}")
            continue
        if mask_image is None:
            print(f"Failed to load mask: {mask_path.name}")
            continue

        if target_rough_image.shape[:2] != mask_image.shape[:2]:
            print(f"Dimension mismatch for {target_rough_path.name}. Resizing mask...")
            mask_image = cv2.resize(mask_image, (target_rough_image.shape[1], target_rough_image.shape[0]))

        target_image = target_rough_image.copy()
        target_image[mask_image == 255] = [255, 255, 255] 

        # This saves the output using the exact same name and extension as the target_rough input
        target_filename = Path(targets_folder) / target_rough_path.name
        cv2.imwrite(str(target_filename), target_image)
        print(f"Saved target image: {target_filename}")

apply_mask_on_target_roughs(target_roughs_folder, masks_folder, targets_folder)