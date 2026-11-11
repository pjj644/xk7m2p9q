with open('furuta_lqr_ctrl/impl/pnr/furuta_lqr_ctrl_tr_content.html', 'r', encoding='utf-8', errors='ignore') as f:
    text = f.read()
import re
matches = [m.start() for m in re.finditer(r'<tr style="color: #FF0000;" class = "error">', text)]
for idx in matches[:5]:
    print(text[idx:idx+350])
    print('='*40)
