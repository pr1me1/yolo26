import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import cv2
from tqdm import tqdm

from plt_detect import PlateDetector


def process_batch(input_dir, output_dir, conf_threshold=0.4, save_crops=True):
    os.makedirs(output_dir, exist_ok=True)
    annotated_dir = os.path.join(output_dir, 'annotated')
    crops_dir = os.path.join(output_dir, 'crops')
    os.makedirs(annotated_dir, exist_ok=True)
    if save_crops:
        os.makedirs(crops_dir, exist_ok=True)

    detector = PlateDetector()
    detector.model.conf = conf_threshold

    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(input_dir).glob(f'*{ext}'))
        image_files.extend(Path(input_dir).glob(f'*{ext.upper()}'))

    if not image_files:
        return


    all_results = []

    for img_path in tqdm(image_files, desc="Processing images"):

        image = cv2.imread(str(img_path))
        if image is None:
            continue

        results = detector.detect_and_extract(image, roi=None)

        annotated = image.copy()
        for i, result in enumerate(results):
            x1, y1, x2, y2 = result['box']
            conf = result['confidence']
            text = result['text']

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label = f"{text} ({conf:.2f})"
            cv2.putText(annotated, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            if save_crops and results:
                plate_img = image[y1:y2, x1:x2]
                crop_name = f"{img_path.stem}_plate_{i + 1}.jpg"
                cv2.imwrite(os.path.join(crops_dir, crop_name), plate_img)

        annotated_path = os.path.join(annotated_dir, f"{img_path.stem}_annotated.jpg")
        cv2.imwrite(annotated_path, annotated)

        all_results.append({
            'filename': img_path.name,
            'detections': len(results),
            'plates': [
                {
                    'text': r['text'],
                    'confidence': float(r['confidence']),
                    'box': r['box']
                }
                for r in results
            ]
        })

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = os.path.join(output_dir, f'batch_results_{timestamp}.json')
    with open(summary_path, 'w') as f:
        json.dump({
            'timestamp': timestamp,
            'input_directory': input_dir,
            'total_images': len(image_files),
            'confidence_threshold': conf_threshold,
            'results': all_results
        }, f, indent=2)

    total_detections = sum(r['detections'] for r in all_results)

    if save_crops:
        print(f"  - Cropped plates: {crops_dir}")
    print(f"  - Summary JSON: {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Batch process images for license plate detection'
    )
    parser.add_argument(
        'input_dir',
        help='Directory containing input images'
    )
    parser.add_argument(
        '-o', '--output',
        default='batch_output',
        help='Output directory (default: batch_output)'
    )
    parser.add_argument(
        '-c', '--confidence',
        type=float,
        default=0.4,
        help='Confidence threshold (default: 0.4)'
    )
    parser.add_argument(
        '--no-crops',
        action='store_true',
        help='Do not save cropped plate images'
    )

    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"Error: {args.input_dir} is not a valid directory")
        return

    process_batch(
        args.input_dir,
        args.output,
        args.confidence,
        save_crops=not args.no_crops
    )
