"""Build main_v04.tex from main_v03.tex (P2 revision). Each edit must match exactly once.
Numbers that depend on still-running analyses are written as @@KEY@@ and filled by p2r_fill_tex.py."""
import re, sys
tex = re.sub(r"\r+\n", "\n", open("main_v03.tex", encoding="utf8", newline="").read())
E = []
def ed(old, new): E.append((old, new))
def between(a, b):
    i, j = tex.find(a), tex.find(b)
    assert i >= 0 and j > i, (a[:40], b[:40], i, j)
    return tex[i:j]

# ---------------------------------------------------------------- preamble, title
ed("% Draft v0.2 -- target: Journal of Neural Engineering (IOP).",
   "% Revision -- target: Journal of Neural Engineering (IOP).")
ed("\\newcommand{\\pp}{\\,pp}",
   "\\newcommand{\\pp}{\\,pp}\n% run-in paragraph headings with a guaranteed space after the heading\n"
   "\\renewcommand{\\paragraph}[1]{\\par\\medskip\\noindent\\textbf{#1}\\enspace}")
ed("""\\title{Evaluation leakage, not inner speech: a controlled re-analysis of the
Chisco sentence-level imagined-speech EEG corpus}""",
r"""% Previous title: Evaluation leakage, not inner speech: a controlled re-analysis of the
% Chisco sentence-level imagined-speech EEG corpus
\title{Evaluation leakage explains the semantic benchmark of the Chisco
imagined-speech EEG corpus: a controlled re-analysis}""")
ed("\\date{Draft v0.2 --- \\today}", "\\date{\\today}")

# ---------------------------------------------------------------- abstract
ed(between("\\noindent\\textbf{Approach.}", "\\medskip\n\\noindent\\textbf{Keywords:}"),
r"""\noindent\textbf{Approach.} We audited the released recordings, labels and
code. We decomposed the released evaluation protocol, a temporally interleaved
split combined with reporting the maximum validation accuracy, one factor at a
time with three seeds per cell, and re-ran the authors' network under its own
protocol. We tested directly whether recording-run identity alone can produce
the published figure. We then tested sentence length and semantic content of the
imagined window under day-held-out evaluation, against permuted-label controls,
the same trial's reading window and a structure-preserving retrieval control,
and bounded each null with an equivalence test.

\noindent\textbf{Main results.} The release has eight structural defects but
good recording quality. @@ABS_FACTORIAL@@
Under the interleaved split, the run a
trial came from could be decoded from imagined-window EEG almost perfectly
(95.7--99.5\%), and predicting each trial's category from its decoded run alone
reached 11.9--16.0\% 39-way accuracy, bracketing the published 13.88\%. Under
day-held-out evaluation, both this route and direct decoding fell to control.
Semantic category was at control in every arm, phase and model class; the
linear 39-way effect is bounded below 1 percentage point and the pairwise
effects below 2. Regression to sentence embeddings retrieved the true sentence
no better than its neighbour in the same run. Sentence length was decodable from
the imagined window, more strongly while the sentence was still on screen; its
increment beyond reading was small and is not excluded (up to about 3 points).
In two further participants analysed with pre-specified predictions, the
semantic null replicated, but the length effect and the reading-window positive
control were weak, and muscle contamination was about three times higher.

\noindent\textbf{Significance.} A decoder that uses only recording-run identity
reaches Chisco's published semantic benchmark under the released split, and the
benchmark disappears under day-held-out evaluation. Within the bounds stated, we
find no trial-specific semantic information in the imagined window. We provide a
leakage-safe loader and protocol, and a reporting checklist for imagined-speech
EEG.

""")

# ---------------------------------------------------------------- introduction
ed("""participants, against ``random'' baselines of 5.52--5.93\\%.""",
r"""participants, against ``random'' baselines of 5.52--5.93\%. The 39 categories
were assigned to the source expressions by clustering combined with manual
annotation, before the expressions were rephrased into the final sentences
\citep{zhang2024chisco}; they are therefore coarse topic labels rather than a
graded measure of meaning.""")
ed("""Here we re-analyse Chisco under a protocol designed against both concerns. We
make five contributions:""",
"""Here we re-analyse Chisco under a protocol designed against both concerns. We
make seven contributions:""")
ed(r"""\item \textbf{A factorial decomposition of the published protocol} that
measures how much of the published margin each leak contributes.""",
r"""\item \textbf{A factorial decomposition of the published protocol}, with
repeated seeds, that measures how much of our replicate's margin each leak
contributes.
\item \textbf{A direct test of the leakage mechanism}: a decoder that sees only
which recording run a trial came from, scored against the published figure.""")
ed(r"""\item \textbf{A decodability ladder} that separates what the imagined window
carries from what the reading cue already provides. It tests a physical target
(sentence length) and semantic targets of decreasing difficulty, with two model
classes.""",
r"""\item \textbf{A decodability ladder} that separates what the imagined window
carries from what the reading cue already provides. It tests a physical target
(sentence length), semantic category targets of decreasing difficulty with two
model classes, and graded semantic content by regression to sentence embeddings.
Each null is bounded by an equivalence test.""")
ed(r"""\item \textbf{A pre-registered confirmation} of the headline results on the two
released participants that the descriptor does not describe, analysed only after
the predictions were fixed.""",
r"""\item \textbf{A confirmation with pre-specified predictions} on the two
released participants that the descriptor does not describe, analysed only after
the predictions were fixed.""")
# merge contributions 3 (re-run of authors' network) unchanged

# ---------------------------------------------------------------- methods
ed("""out entirely during discovery and used them as a confirmation cohort: predictions
were written down before either participant was analysed, and the discovery
pipeline was then applied without change (section~\\ref{sec:confirm}).""",
r"""out entirely during discovery and used them as a confirmation cohort. The
predictions were written into the project's analysis notes before either
participant was loaded, and the discovery pipeline was then applied without
change (section~\ref{sec:confirm}). No time-stamped public registration exists,
so we call these predictions \emph{pre-specified} rather than pre-registered.""")
ed(r"""\paragraph{Statistics.} The unit of replication is the fold (participant
$\times$ day), or the pair-fold for pairwise semantic tasks. Effects are
reported as the mean difference from the control in percentage points (pp),
with 95\% $t$ intervals across folds. Significance uses a one-sided sign test
on the fold-wise differences.""",
r"""\paragraph{Statistics.} The unit of replication is the fold (participant
$\times$ day). For pairwise semantic tasks the fold value is the mean over the
36 category pairs, so that the discovery and confirmation cohorts are tested in
the same way. Effects are reported as the mean difference from the control in
percentage points (pp), with 95\% $t$ intervals across folds. Significance uses
a one-sided sign test on the fold-wise differences; within each family of tests
(length, pairwise category, retrieval) we also report Holm-corrected $p$ values.

\paragraph{Equivalence bounds.} To calibrate the nulls we fixed a smallest
effect of interest for each target before computing the bounds: 1\pp{} for
39-way category, 2\pp{} for 9-way and pairwise category and for every
paired-minus-mispaired increment, and 0.02 normalised rank accuracy for
retrieval. We report the 90\% $t$ interval across folds, which is equivalent to
two one-sided tests at $\alpha = 0.05$ (TOST); an effect is called bounded when
the whole interval lies within $\pm$ the smallest effect of interest.""")
ed(r"""\item reading plus the imagined window of a randomly chosen other trial
(``mispaired'').
\end{enumerate}
The mispaired arm has the same number of features as the paired arm but no
trial correspondence. Paired minus mispaired is therefore the information the
imagined window adds beyond reading, at fixed capacity.""",
r"""\item reading plus the imagined window of a randomly chosen other trial
(``mispaired'').
\end{enumerate}
The mispaired arm has the same number of features as the paired arm but no
trial correspondence. Paired minus mispaired is therefore the information the
imagined window adds beyond reading, at fixed capacity. A randomly drawn trial
also lacks the slow state that the paired window shares with its reading window,
so a linear model could use the paired window to denoise the reading features
even without label information. We therefore repeated the nested tests with the
imagined window taken from the \emph{adjacent} trial in the same run, which
preserves slow state while breaking trial correspondence.""")
ed("""L2-regularised multinomial logistic regression fit by full-batch Adam
($\\lambda = 20$, 250--300 steps), with features $z$-scored using training-fold
statistics only.""",
r"""L2-regularised multinomial logistic regression fit by full-batch Adam
($\lambda = 20$, 250--300 steps), with features $z$-scored using training-fold
statistics only. Because a fixed $\lambda$ can penalise arms with more features,
the nested and frequency comparisons were repeated with $\lambda$ tuned per arm
by inner leave-one-training-day-out cross-validation over $\{2, 20, 200,
2000\}$.""")
ed(r"""\item \textbf{Protocol factorial} (compact EEGNet, 125\,Hz, sub-01, 39-way).
Split $\{$interleaved \texttt{index \% 5 == 1}, day-held-out$\}$ $\times$
selection $\{$maximum validation accuracy over epochs; epoch chosen on a random
half of the evaluation set and reported on the other half$\}$.""",
r"""\item \textbf{Protocol factorial} (compact EEGNet, 125\,Hz, sub-01, 39-way).
Split $\{$interleaved \texttt{index \% 5 == 1}, day-held-out$\}$ $\times$
selection $\{$maximum validation accuracy over epochs; epoch chosen on a random
half of the evaluation set and reported on the other half$\}$. One network was
trained per split, seed and label condition (real or permuted), three seeds
(42, 1, 2), storing every epoch's predictions; the two selection rules were then
applied to the same trainings, with 200 random half-splits for the held-out
rule. Intervals are across seeds for the interleaved split and across seeds and
day folds for the day-held-out split.
\item \textbf{Run-identity route} (linear model, sub-01 to sub-03). On the
imagined-window features we trained (A) the category decoder, (B) its
permuted-label control, and (C) a run decoder whose predicted run was mapped to
that run's most frequent training category; (D) is (C) given the true run, and
(E) always predicts the most frequent training category. All were evaluated
under the interleaved split and under the five day folds.""")
ed(r"""\item \emph{Sentence length:} short ($\le$7 characters) vs long
($\ge$11 characters), first in the imagined window, then with frequency and
timing controls, then in the reading window over a matched 3.3\,s, then in
nested form.""",
r"""\item \emph{Sentence length:} short ($\le$7 characters) vs long
($\ge$11 characters), first in the imagined window, then with frequency and
timing controls, then in the reading window over a matched 3.3\,s, then in
nested form. Among the phase-matched trials this leaves 1,931/1,090,
1,966/1,112 and 1,353/779 short/long trials for sub-01 to sub-03 (1,927/1,061
and 1,391/849 for sub-04 and sub-05).""")
ed(r"""\item \emph{Capacity test:} the nested length and 9-way tasks repeated with
EEGNet on raw 125\,Hz epochs (sub-01 and sub-02).
\end{itemize}""",
r"""\item \emph{Capacity test:} the nested length and 9-way tasks repeated with
EEGNet on raw 125\,Hz epochs (sub-01 and sub-02).
\item \emph{Graded semantics:} ridge regression from window features to LaBSE
sentence embeddings \citep{feng2022labse}, residualised on sentence length and
its square within the training fold, with $\lambda$ chosen by inner
leave-one-day-out cross-validation. Each test prediction ranks all test-day
sentences of equal length by cosine similarity; we report normalised rank
accuracy (NRA; 0.5 is chance). Two controls were used: permuted training
targets, and a structure-preserving control that scores each prediction against
the \emph{adjacent} trial's sentence in the same run. If retrieval reflects slow
state shared by neighbouring trials rather than the trial's own sentence, the
two scores are equal.
\end{itemize}""")
ed(r"""\item \textbf{Repetition reliability.} For the 179 sentences a participant saw
more than once, the correlation between the two presentations' feature vectors
was compared against pairs of different sentences drawn from the same two runs
and matched for character count.""",
r"""\item \textbf{Repetition reliability.} For the 179 sentences a participant saw
more than once, the correlation between the two presentations' feature vectors
was compared against pairs of different sentences drawn from the same two runs
and matched for character count. Because whole-vector correlations are dominated
by run-level spectral profiles, we repeated the test on run-centred features and
on run-centred features whitened with a Ledoit--Wolf covariance estimate.""")
ed("""its stimulus list and was excluded, leaving 6,004 and 4,396 matched trials.""",
r"""its stimulus list and was excluded, leaving 6,004 and 4,396 matched trials.
All other confirmation runs (44 of 45 for sub-05, 45 of 45 for sub-04) align
exactly with their stimulus lists, and the signal-quality metrics of the
discovery cohort were computed for both participants.""")

exec(open("p2r_revise_tex_part2.py", encoding="utf8").read())

out = tex
for old, new in E:
    n = out.count(old)
    assert n == 1, (n, old[:90])
    out = out.replace(old, new)
open("main_v04_template.tex", "w", encoding="utf8", newline="\n").write(out)
print("edits", len(E), "placeholders", sorted(set(re.findall(r"@@(\w+)@@", out))))
