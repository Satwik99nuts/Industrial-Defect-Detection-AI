import os
import xml.etree.ElementTree as ET

CLASS_MAP = {
    'crazing': 0, 'inclusion': 1, 'patches': 2,
    'pitted_surface': 3, 'rolled-in_scale': 4, 'scratches': 5
}

def convert_annotation(xml_path, output_txt_path, img_width=200, img_height=200):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    lines = []
    for obj in root.findall('object'):
        class_name = obj.find('name').text.strip().lower()
        if class_name not in CLASS_MAP:
            continue
        class_id = CLASS_MAP[class_name]
        bbox = obj.find('bndbox')
        xmin = float(bbox.find('xmin').text)
        ymin = float(bbox.find('ymin').text)
        xmax = float(bbox.find('xmax').text)
        ymax = float(bbox.find('ymax').text)
        cx = ((xmin + xmax) / 2) / img_width
        cy = ((ymin + ymax) / 2) / img_height
        w  = (xmax - xmin) / img_width
        h  = (ymax - ymin) / img_height
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    if lines:
        os.makedirs(os.path.dirname(output_txt_path), exist_ok=True)
        with open(output_txt_path, 'w') as f:
            f.write('\n'.join(lines))

def process_split(split):
    ann_dir = f'dataset/NEU-DET/{split}/annotations'
    converted, skipped = 0, 0
    if not os.path.exists(ann_dir):
        print(f"Directory not found: {ann_dir}")
        return
    for xml_file in os.listdir(ann_dir):
        if not xml_file.endswith('.xml'):
            continue
        base_name = os.path.splitext(xml_file)[0]
        class_folder = next((c for c in CLASS_MAP if base_name.startswith(c)), None)
        if not class_folder:
            skipped += 1
            continue
        img_path = f'dataset/NEU-DET/{split}/images/{class_folder}/{base_name}.jpg'
        if not os.path.exists(img_path):
            skipped += 1
            continue
        convert_annotation(
            os.path.join(ann_dir, xml_file),
            f'dataset/NEU-DET/{split}/labels/{class_folder}/{base_name}.txt'
        )
        converted += 1
    print(f"  {split}: {converted} converted, {skipped} skipped")

print("Converting annotations...")
process_split('train')
process_split('validation')
print("Done.")
