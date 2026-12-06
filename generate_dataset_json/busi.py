import os
import json


class BusiSolver(object):
    """Generate meta.json for BUSI (Breast Ultrasound Images Dataset).

    BUSI directory structure::

        Dataset_BUSI_with_GT/
        ├── benign/       images + masks   → anomaly
        ├── malignant/    images + masks   → anomaly
        └── normal/       images (+ masks) → normal

    Image naming:  ``benign (1).png``  /  ``benign (1)_mask.png``
    Some images have multiple masks (``_mask_1.png``, ``_mask_2.png``) —
    only the primary ``_mask.png`` is used.
    """

    CLSNAMES = ['breast']

    # Species → anomaly label
    NORMAL_SPECIES = {'normal'}

    def __init__(self, root='data/busi'):
        self.root = root
        self.meta_path = os.path.join(root, 'meta.json')

    def run(self):
        info = dict(train={}, test={})
        anomaly_count = 0
        normal_count = 0

        for cls_name in self.CLSNAMES:
            cls_info = []

            # BUSI has no cls_name subdirectory — species folders live at root
            species = sorted(os.listdir(self.root))
            # Keep only directories (filter out meta.json if already exists)
            species = [s for s in species
                       if os.path.isdir(os.path.join(self.root, s))]

            for specie in species:
                is_abnormal = specie not in self.NORMAL_SPECIES
                specie_dir = os.path.join(self.root, specie)
                all_files = os.listdir(specie_dir)

                # Image files: *.png that do NOT contain '_mask'
                image_files = sorted([
                    f for f in all_files
                    if f.endswith('.png') and '_mask' not in f
                ])

                for img_name in image_files:
                    stem = img_name.replace('.png', '')
                    mask_name = f'{stem}_mask.png'
                    mask_full = os.path.join(specie_dir, mask_name)

                    if is_abnormal:
                        if os.path.isfile(mask_full):
                            mask_path = f'{specie}/{mask_name}'
                        else:
                            # Anomalous image without mask — skip
                            print(f'  [WARN] missing mask for {specie}/{img_name}, skipping')
                            continue
                        anomaly_count += 1
                    else:
                        mask_path = ''
                        normal_count += 1

                    info_img = dict(
                        img_path=f'{specie}/{img_name}',
                        mask_path=mask_path,
                        cls_name=cls_name,
                        specie_name=specie,
                        anomaly=1 if is_abnormal else 0,
                    )
                    cls_info.append(info_img)

            info['test'][cls_name] = cls_info

        os.makedirs(os.path.dirname(self.meta_path), exist_ok=True)
        with open(self.meta_path, 'w') as f:
            json.dump(info, f, indent=4)
            f.write('\n')

        print(f'BUSI meta.json written to {self.meta_path}')
        print(f'  normal samples:  {normal_count}')
        print(f'  anomaly samples: {anomaly_count}')
        print(f'  total:           {normal_count + anomaly_count}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='Generate meta.json for BUSI dataset')
    parser.add_argument('--root', type=str, required=True,
                        help='Path to BUSI dataset root directory')
    args = parser.parse_args()
    runner = BusiSolver(root=args.root)
    runner.run()
