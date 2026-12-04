data=open('/home/claude/busla_model/dash/proto_data.js').read()
page=open('page.html').read().replace('/*DATA*/',data)
open('artifact.html','w').write(page)
open('prototype.html','w').write('<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n'+page.replace('<style>','</head><body>\n<style>',0).replace('<script>/*','<script>/*')+'\n</body></html>\n')
