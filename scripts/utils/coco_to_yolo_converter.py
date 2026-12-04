#!/usr/bin/env python3
"""
COCO to YOLO Format Converter

This script converts COCO format annotations to YOLO format for use with YOLO models.
YOLO expects labels in the format: class_id x_center y_center width height (normalized)
"""

import json
import os
import argparse
from pathlib import Path
import numpy as np


def convert_bbox_to_yolo(bbox, img_width, img_height):
    """
    Convert COCO bbox [x, y, width, height] to YOLO format [x_center, y_center, width, height] (normalized)
    
    Args:
        bbox: COCO bbox [x, y, width, height]
        img_width: Image width
        img_height: Image height
    
    Returns:
        YOLO bbox [x_center, y_center, width, height] (normalized)
    """
    x, y, w, h = bbox
    
    # Convert to center coordinates
    x_center = x + w / 2
    y_center = y + h / 2
    
    # Normalize by image dimensions
    x_center_norm = x_center / img_width
    y_center_norm = y_center / img_height
    w_norm = w / img_width
    h_norm = h / img_height
    
    return [x_center_norm, y_center_norm, w_norm, h_norm]


def convert_coco_to_yolo(coco_json_path, output_dir, class_mapping=None):
    """
    Convert COCO annotations to YOLO format
    
    Args:
        coco_json_path: Path to COCO JSON file
        output_dir: Directory to save YOLO labels
        class_mapping: Dictionary mapping COCO category IDs to YOLO class IDs
    """
    
    # Load COCO annotations
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Default class mapping if none provided
    if class_mapping is None:
        # Create mapping from COCO categories
        class_mapping = {}
        for cat in coco_data.get('categories', []):
            class_mapping[cat['id']] = cat['id']  # Keep original IDs
    
    # Group annotations by image
    annotations_by_image = {}
    for ann in coco_data.get('annotations', []):
        image_id = ann['image_id']
        if image_id not in annotations_by_image:
            annotations_by_image[image_id] = []
        annotations_by_image[image_id].append(ann)
    
    # Create image info lookup
    image_info = {img['id']: img for img in coco_data.get('images', [])}
    
    # Convert each image's annotations
    for image_id, annotations in annotations_by_image.items():
        if image_id not in image_info:
            continue
            
        img_info = image_info[image_id]
        img_width = img_info['width']
        img_height = img_info['height']
        
        # Create YOLO label file
        label_filename = os.path.splitext(img_info['file_name'])[0] + '.txt'
        label_path = os.path.join(output_dir, label_filename)
        
        with open(label_path, 'w') as f:
            for ann in annotations:
                # Get class ID
                coco_class_id = ann['category_id']
                yolo_class_id = class_mapping.get(coco_class_id, coco_class_id)
                
                # Convert bbox
                bbox = ann['bbox']
                yolo_bbox = convert_bbox_to_yolo(bbox, img_width, img_height)
                
                # Write YOLO format: class_id x_center y_center width height
                line = f"{yolo_class_id} {' '.join([f'{coord:.6f}' for coord in yolo_bbox])}\n"
                f.write(line)
    
    print(f"Converted {len(annotations_by_image)} images to YOLO format")
    print(f"Labels saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Convert COCO annotations to YOLO format')
    parser.add_argument('coco_json', help='Path to COCO JSON file')
    parser.add_argument('output_dir', help='Output directory for YOLO labels')
    parser.add_argument('--class-mapping', help='JSON file with class ID mapping')
    
    args = parser.parse_args()
    
    # Load class mapping if provided
    class_mapping = None
    if args.class_mapping:
        with open(args.class_mapping, 'r') as f:
            class_mapping = json.load(f)
    
    convert_coco_to_yolo(args.coco_json, args.output_dir, class_mapping)


if __name__ == '__main__':
    main()
