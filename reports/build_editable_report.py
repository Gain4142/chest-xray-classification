"""Generate a natively editable Word version of the final evaluation report."""
import json
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT/'reports/CXR_Final_Evaluation_Report.docx'


def font(run,size=11,bold=False):
    run.font.name='Malgun Gothic'
    run.font.size=Pt(size)
    run.font.bold=bold
    run.font.color.rgb=RGBColor(0,0,0)
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'맑은 고딕')


def setup_paragraph(p,after=8,leading=16.4):
    p.paragraph_format.space_before=Pt(0)
    p.paragraph_format.space_after=Pt(after)
    p.paragraph_format.line_spacing=Pt(leading)
    p.paragraph_format.widow_control=True


def hyperlink(p,label,url):
    link=OxmlElement('w:hyperlink')
    link.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    run=OxmlElement('w:r'); props=OxmlElement('w:rPr')
    fonts=OxmlElement('w:rFonts');fonts.set(qn('w:ascii'),'Malgun Gothic');fonts.set(qn('w:hAnsi'),'Malgun Gothic');fonts.set(qn('w:eastAsia'),'맑은 고딕')
    props.append(fonts)
    color=OxmlElement('w:color');color.set(qn('w:val'),'175D8F');props.append(color)
    size=OxmlElement('w:sz');size.set(qn('w:val'),'18');props.append(size)
    run.append(props);text=OxmlElement('w:t');text.text=label;run.append(text);link.append(run);p._p.append(link)


def main():
    structure=ROOT/'tmp/editable_report/structure.json'
    subprocess.run([sys.executable,str(ROOT/'reports/build_final_report.py'),'--export-structure',str(structure),'--structure-only'],check=True)
    pages=json.loads(structure.read_text(encoding='utf-8'))
    doc=Document(); section=doc.sections[0]
    section.page_width=Inches(8.5);section.page_height=Inches(11)
    section.left_margin=section.right_margin=Pt(48)
    section.top_margin=Pt(47);section.bottom_margin=Pt(42)
    section.header_distance=section.footer_distance=Pt(18)
    for name,size in [('Normal',11),('Title',22),('Heading 1',14),('Caption',9)]:
        style=doc.styles[name]
        style.font.name='Malgun Gothic';style.font.size=Pt(size);style.font.color.rgb=RGBColor(0,0,0)
        style.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'맑은 고딕')
        style.paragraph_format.space_after=Pt(8)
        style.paragraph_format.line_spacing=Pt(16.4 if name=='Normal' else 20 if name=='Heading 1' else 31 if name=='Title' else 13)
        ppr=style.element.get_or_add_pPr()
        for border in list(ppr.findall(qn('w:pBdr'))):ppr.remove(border)
    doc.styles['Title'].font.bold=True
    doc.styles['Heading 1'].font.bold=True
    doc.styles['Heading 1'].paragraph_format.space_before=Pt(9)
    doc.styles['Heading 1'].paragraph_format.keep_with_next=True
    header=section.header.paragraphs[0];setup_paragraph(header,0,10)
    font(header.add_run('흉부 엑스레이 폐렴 라벨 분류  |  최종 평가'),8)
    footer=section.footer.paragraphs[0];setup_paragraph(footer,0,10)
    doc.styles['Footer'].paragraph_format.tab_stops.clear_all()
    footer.paragraph_format.tab_stops.clear_all()
    footer.paragraph_format.tab_stops.add_tab_stop(Pt(516),WD_TAB_ALIGNMENT.RIGHT)
    font(footer.add_run('NIH ChestX-ray14 내부 평가  ·  2026년 11월 30일\t'),8)
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    for i,blocks in enumerate(pages):
        first=True
        for block in blocks:
            kind=block[0]
            if kind in ('title','heading','text','small','bullet'):
                p=doc.add_paragraph(style='Title' if kind=='title' else 'Heading 1' if kind=='heading' else 'Normal')
                if first and i:p.paragraph_format.page_break_before=True
                first=False
                if kind=='title':
                    setup_paragraph(p,15,31);font(p.add_run(block[1]),22,True)
                elif kind=='heading':
                    p.paragraph_format.space_before=Pt(9);p.paragraph_format.space_after=Pt(9)
                    font(p.add_run(block[1]),14,True)
                else:
                    setup_paragraph(p,8,13 if kind=='small' else 16.4)
                    font(p.add_run(('• ' if kind=='bullet' else '')+block[1]),8.7 if kind=='small' else 10.8)
            elif kind=='table':
                _,headers,rows,widths=block
                t=doc.add_table(rows=1,cols=len(headers));t.autofit=False
                for col,width in zip(t.columns,widths):col.width=Pt(width)
                for values,row in zip([headers,*rows],[t.rows[0],*[t.add_row() for _ in rows]]):
                    for j,(cell,value,width) in enumerate(zip(row.cells,values,widths)):
                        cell.width=Pt(width)
                        p=cell.paragraphs[0];setup_paragraph(p,0,14)
                        font(p.add_run(str(value)),10,values is headers)
                        tcpr=cell._tc.get_or_add_tcPr()
                        margins=OxmlElement('w:tcMar')
                        for side,n in [('top',100),('bottom',100),('left',140),('right',140)]:
                            e=OxmlElement('w:'+side);e.set(qn('w:w'),str(n));e.set(qn('w:type'),'dxa');margins.append(e)
                        tcpr.append(margins)
                        borders=OxmlElement('w:tcBorders')
                        bottom=OxmlElement('w:bottom');bottom.set(qn('w:val'),'single');bottom.set(qn('w:sz'),'4' if values is headers else '2');bottom.set(qn('w:color'),'6F7880' if values is headers else 'D7DCE0');borders.append(bottom);tcpr.append(borders)
                        if values is headers:
                            shading=OxmlElement('w:shd');shading.set(qn('w:fill'),'EDF0F2');tcpr.append(shading)
                    trpr=row._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
                t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
                p=doc.add_paragraph();setup_paragraph(p,0,5);font(p.add_run(''),1)
            elif kind=='figure':
                _,path,caption,maxheight=block
                with Image.open(ROOT/path) as im:w,h=im.size
                width=516;height=width*h/w
                if maxheight and height>maxheight:height=maxheight;width=height*w/h
                p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before=Pt(0);p.paragraph_format.space_after=Pt(4)
                # Inherited exact body line height would clip inline figures.
                p.paragraph_format.line_spacing=1.0
                p.paragraph_format.keep_with_next=True
                p.add_run().add_picture(str(ROOT/path),width=Pt(width),height=Pt(height))
                p=doc.add_paragraph(style='Caption');setup_paragraph(p,9,13);font(p.add_run(caption),9)
            elif kind=='references':
                p=doc.add_paragraph();setup_paragraph(p,8,13)
                for ri,row in enumerate(block[1]):
                    if ri:p.add_run().add_break()
                    for li,(label,url) in enumerate(row):
                        if li:font(p.add_run(' / '),9)
                        hyperlink(p,label,url)
    doc.core_properties.title='흉부 엑스레이 폐렴 라벨 분류 평가 보고서'
    doc.core_properties.author='CXR Project'
    doc.core_properties.subject='편집 가능한 최종 평가 보고서'
    # No document protection, locked content controls, text boxes or flattened text.
    doc.save(TARGET)
    print(TARGET)


if __name__=='__main__':main()
