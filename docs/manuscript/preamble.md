# Typesetting

```latex
\usepackage{amsmath,amssymb,booktabs,longtable,array,graphicx,float}
\usepackage{needspace,etoolbox,multicol}
\floatplacement{figure}{H}
\usepackage{microtype}
\usepackage{hyperref}
\input{../data/semweft-hypertext.tex}
\AtBeginDocument{\hypersetup{colorlinks=true,allcolors=SemweftLink}}
% Keep the complete outline together while retaining the configured body size.
% Reserve space for subsection numbers with two digits on each side of the point.
\makeatletter
% Reduce the gaps between major entries in the outline without shrinking the text.
\patchcmd{\l@section}{\addvspace{1.0em \@plus\p@}}{\addvspace{0.23em \@plus\p@}}{}{\PackageWarning{semweft}{Section contents spacing could not be applied}}
\renewcommand*\l@subsection{\@dottedtocline{2}{1.5em}{3.3em}}
\makeatother
\let\SemweftFullContents\tableofcontents
\renewcommand{\tableofcontents}{\input{../data/semweft-graphical-abstracts.tex}{\value{tocdepth}=2\relax\fontsize{8.5pt}{10pt}\selectfont\setlength{\columnsep}{1.4em}\begin{multicols}{2}\SemweftFullContents\end{multicols}}}
```
