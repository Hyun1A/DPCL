import argparse
import io
import json
import os

import pyarrow.parquet as pq
from PIL import Image

FINE = ['apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle', 'bicycle', 'bottle',
        'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel', 'can', 'castle', 'caterpillar', 'cattle',
        'chair', 'chimpanzee', 'clock', 'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
        'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster', 'house', 'kangaroo', 'keyboard',
        'lamp', 'lawn_mower', 'leopard', 'lion', 'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain',
        'mouse', 'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear', 'pickup_truck', 'pine_tree',
        'plain', 'plate', 'poppy', 'porcupine', 'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket',
        'rose', 'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake', 'spider',
        'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table', 'tank', 'telephone', 'television', 'tiger', 'tractor',
        'train', 'trout', 'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm']
COARSE = ['aquatic_mammals', 'fish', 'flowers', 'food_containers', 'fruit_and_vegetables',
          'household_electrical_devices', 'household_furniture', 'insects', 'large_carnivores',
          'large_man-made_outdoor_things', 'large_natural_outdoor_scenes', 'large_omnivores_and_herbivores',
          'medium_mammals', 'non-insect_invertebrates', 'people', 'reptiles', 'small_mammals', 'trees',
          'vehicles_1', 'vehicles_2']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--raw', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()

    root = os.path.join(a.out, 'cifar100', 'data')
    fine2coarse = {}
    for split in ['train', 'test']:
        t = pq.read_table(os.path.join(a.raw, f'{split}.parquet'))
        imgs = t.column('img').to_pylist()
        fine = t.column('fine_label').to_pylist()
        coarse = t.column('coarse_label').to_pylist()
        for c in FINE:
            os.makedirs(os.path.join(root, split, c), exist_ok=True)
        for i, (im, f, c) in enumerate(zip(imgs, fine, coarse)):
            fine2coarse[FINE[f]] = COARSE[c]
            img = Image.open(io.BytesIO(im['bytes'])).convert('RGB')
            img.save(os.path.join(root, split, FINE[f], f'{i:05d}.png'))
        print(split, len(imgs))
    with open(os.path.join(a.out, 'cifar100', 'meta.json'), 'w') as fp:
        json.dump({'classes': FINE, 'superclasses': COARSE, 'fine2coarse': fine2coarse}, fp, indent=1)


if __name__ == '__main__':
    main()
