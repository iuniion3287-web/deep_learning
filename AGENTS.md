# 이 저장소에서 작업하는 에이전트에게

이 저장소의 목적은 **ALK 비소세포폐암 가상 스크리닝 보고서(`report/final.pdf`, PDF 하나만 만든다)를 `skill/screening-report/SKILL.md` 로 만드는 것**이다.
조판이 끝나면 같은 PDF 가 바탕화면에 `딥러닝_보고서.pdf` 로도 복사된다(조판기가 현재 사용자 계정에서 바탕화면을 찾는다).
사본일 뿐이므로 바탕화면이 없는 환경에서는 만들어지지 않으며, 그것은 실패가 아니다.

## 보고서 요청을 받으면

1. **`screening-report` 스킬만 사용한다.** `skill/screening-report/SKILL.md` 를 처음부터 끝까지 읽고 맨 앞의 "실행 절차" 5단계를 그대로 따른다.
2. **다른 보고서·문서 스킬은 쓰지 않는다.** 특히 `docx-report-writer` 같은 범용 docx 보고서 스킬은 이 저장소에서 쓰지 않는다.
   범용 스킬은 표지·소속·본문을 자체 양식으로 새로 만들어, `experiment/figures/` 의 그림과 계산 결과가 빠진다.
   스킬 목록에 보이더라도 호출하지 않는다.
3. 조사·검색으로 새 문헌이나 수치를 만들지 않는다. 문헌은 `experiment/references.json`, 수치는 `python report/build_report.py --brief` 가 출력한 사실만 쓴다.
4. 소속·학번·저자 이름을 지어내지 않는다. 표지·목차·그림·표·참고문헌은 조판기(`report/typeset.py`)가 만든다. 직접 docx 를 만들지 않는다.
5. API 키는 파일·스킬·출력 어디에도 쓰지 않는다. 키가 필요한 인자 없는 `python report/build_report.py` 는 실행하지 않는다.

6. `report/previous_run/` 은 저자가 이전에 만든 결과 보관본이다. 읽거나 복사하지 않는다. 본문은 네가 새로 쓴다.

## 한 줄 절차

```
python report/build_report.py --brief        # 작업 지시서를 읽고
# report/sections/0.md ~ 8.md 에 절마다 본문만 쓴다 (SKILL.md 3단계)
python report/build_report.py --check        # 문제가 0건이 될 때까지 고친다
python report/build_report.py --typeset-only # report/final.pdf + 바탕화면 딥러닝_보고서.pdf 생성
```
