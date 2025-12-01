#!/usr/bin/env python3
import re
import os

files_to_fix = [
    'AEGIS/src/data_generation/generate_dataset.py',
    'AEGIS/src/data_generation/validate_dataset.py',
    'AEGIS/src/preprocessing/preprocessor.py',
    'AEGIS/src/prediction/predict_hotspots.py',
    'AEGIS/src/models/transformers/train_cst_transformer.py'
]

# Comprehensive emoji pattern
emoji_pattern = re.compile(
    "["
    "\U0001F300-\U0001F9FF"  # Emoji range
    "\U0001F600-\U0001F64F"  # Emoticons
    "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
    "\U0001FA00-\U0001FA6F"  # Chess Symbols
    "\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
    "\U00002500-\U00002BEF"  # Chinese characters
    "\U00002702-\U000027B0"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001f926-\U0001f937"
    "\U00010000-\U0010ffff"
    "\u2640-\u2642"
    "\u2600-\u2B55"
    "\u200d"
    "\u23cf"
    "\u23e9"
    "\u231a"
    "\ufe0f"  # dingbats
    "\u3030"
    "]+",
    flags=re.UNICODE
)

for filepath in files_to_fix:
    try:
        if not os.path.exists(filepath):
            continue
            
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original_content = content
        # Replace emojis with [*]
        content = emoji_pattern.sub('[*]', content)
        
        # Clean up multiple consecutive [*]
        content = re.sub(r'\[\*\]\s*\[\*\]', '[*]', content)
        
        if content != original_content:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f'[OK] Fixed {filepath}')
        else:
            print(f'[SKIP] No changes needed: {filepath}')
    except Exception as e:
        print(f'[ERROR] {filepath}: {e}')

print('\n[SUCCESS] All emoji characters have been removed!')
