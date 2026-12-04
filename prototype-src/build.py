import base64,sys
data=open('/home/claude/busla_model/dash/proto_data.js').read()
page=open('page.html').read().replace('/*DATA*/',data)
# public build (GitHub/Vercel): Thmanyah via local() only, no font files (licence forbids hosting them)
open('prototype.html','w').write('<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n'+page+'\n</html>\n')
# private Claude artifact: Thmanyah embedded so it shows on any device of the owner
F=sys.argv[1] if len(sys.argv)>1 else None
ff=''
if F:
  for w,n in [(400,'Regular'),(700,'Bold'),(900,'Black')]:
    b=base64.b64encode(open(f'{F}/thmanyahsans-{n}.woff2','rb').read()).decode()
    ff+=f'@font-face{{font-family:"BZ Ar";font-weight:{w};font-display:swap;src:url(data:font/woff2;base64,{b}) format("woff2")}}\n'
open('artifact.html','w').write(page.replace('/*FONTS*/',ff))
