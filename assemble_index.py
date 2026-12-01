#!/usr/bin/env python3
parts = [
    'sections/part1_styles.html',
    'sections/part2_header_hero.html',
    'sections/part3_services.html',
    'sections/part4_studio_order.html',
    'sections/part5_strip_testimonials_footer.html',
    'sections/part6_modals.html',
    'sections/part7_scripts.html'
]
assembled = ''.join(open(p, 'r', encoding='utf-8').read() for p in parts)
with open('index.html', 'w', encoding='utf-8') as f:
    f.write(assembled)
print(f"Assembled index.html ({len(assembled)} bytes)")
