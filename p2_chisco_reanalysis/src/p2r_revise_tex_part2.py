# part 2 of p2r_revise_tex.py: results, discussion, back matter, supplement (exec'd in the same namespace)

# ---------------------------------------------------------------- results: release quality
ed(r"""\item labels align exactly with the stimulus lists in all 135 runs.
\end{itemize}""",
r"""\item labels align exactly with the stimulus lists in all 135 runs.
\end{itemize}
The confirmation participants differ (supplementary figure~S3). Their broadband
amplitude is similar (median SD 5.12 and 7.01\,\textmu V), but their muscle
index is about three times higher (0.664 and 0.507) and their line-noise ratio
four to five times higher (1.62\% and 1.33\%). In sub-04 the muscle index is
elevated from the first run; in sub-05 it rises over the recording. Neither has
non-finite samples or flat channels, and all runs except sub-05 run~11 align
exactly with their stimulus lists.""")

# ---------------------------------------------------------------- results: factorial
ed(between("Varying each factor alone (figure~\\ref{fig:protocol};", "\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\textwidth]{figures/fig1_protocol_factorial.png}"),
r"""Varying each factor alone (figure~\ref{fig:protocol};
table~\ref{tab:protocol}), with three seeds per training and 200 random
half-splits for the held-out selection rule: @@FAC_TEXT@@

These margins are those of our compact replicate, not of the published network;
section~\ref{sec:runid} shows how the published figure itself can arise.

The controls themselves sit at @@FAC_CTRL_RANGE@@, above the 2.56\% uniform rate
and close to the 4.83\% majority class. This is the expected behaviour of a
permuted-label model that learns the class prior. The descriptor's 5.5--5.9\%
``random'' baselines should be read in the same way: as a prior-learning null,
not chance.

""")
ed(r"""(blue) and permuted (grey) labels. Right: margin over the control. Published =
interleaved split + maximum over epochs. Interleaved cells are single splits;
day-held-out cells average 5 folds.}""",
r"""(blue) and permuted (grey) labels. Right: margin over the control with 95\%
intervals. Published = interleaved split + maximum over epochs. Three seeds per
training; interleaved intervals are across seeds, day-held-out intervals across
seeds $\times$ 5 day folds; held-out selection averages 200 random half-splits.}""")
ed(between("Cell & Split & Selection & Real & Control & Margin \\\\\n\\midrule\n", "\\bottomrule\n\\end{tabular}\n\\end{table}\n\n\\subsection{The published network"),
"Cell & Split & Selection & Real & Control & Margin [95\\% CI] \\\\\n\\midrule\n@@FAC_ROWS@@\n")
ed("\\caption{Protocol factorial (sub-01, 39-way). Accuracy in \\%; margin in pp.}",
   "\\caption{Protocol factorial (sub-01, 39-way; three seeds). Accuracy in \\%; margin in pp.}")
ed("\\begin{tabular}{@{}lllrrr@{}}\n\\toprule\nCell & Split & Selection & Real",
   "\\begin{tabular}{@{}lllrrl@{}}\n\\toprule\nCell & Split & Selection & Real")

# ---------------------------------------------------------------- results: authors' network
ed("""The authors' code evaluates every 100 optimiser steps. With 4,951 training
trials and batch 16, the reported figure is the maximum over 31 evaluations, not
over 10 epochs.""",
r"""The authors' code evaluates every 100 optimiser steps. Their interleaved split
gives 4,994 training and 1,249 validation epochs for sub-01. Our harness also
removed the 43 training epochs whose sentence recurs in the validation set,
which the authors' code does not do, leaving 4,951; this can only make our
reproduction more conservative. With batch 16 over 10 epochs, the reported
figure is the maximum over 31 evaluations, not over 10 epochs.""")
ed(r"""\item their own permuted-input control (\texttt{rand\_guess}) reached
\textbf{7.29\%}, peaking at step 3,000.
\end{itemize}""",
r"""\item their own permuted-input control (\texttt{rand\_guess}) reached
\textbf{7.29\%}, peaking at step 3,000.
\end{itemize}
A 7.29\% control is not anomalous under this protocol. The largest category in
the 1,249-trial validation set holds 5.84\% of it, more than the 4.83\%
corpus-wide majority, so a model that has learned only class frequencies can
score about 5.8\%. Taking the maximum over 31 evaluations adds the rest: for 31
independent binomial draws at 5.84\% on 1,249 trials, the expected maximum is
7.2\% (5th--95th percentile 6.7--7.9\%).""")
ed("""We did not take the authors' network through the remaining protocol cells. The
factorial in section~\\ref{sec:factorial} already attributes the published margin,
and those 48 trainings need GPU time that was not available to us.""",
"@@AUTHORS_PUBLISHED_ALL@@\n\n" + chr(92) + "paragraph{The same network under honest evaluation.} @@AUTHORS_HONEST@@")

# ---------------------------------------------------------------- results: run identity (new subsection)
ed(r"""\subsection{What the imagined window carries}""",
r"""\subsection{Run identity alone reaches the published figure}\label{sec:runid}

Category composition differs strongly between runs: no run holds all 39
categories (supplementary figure~S2). Under an interleaved split, every test
trial has training trials from its own run, recorded minutes apart. A decoder
can therefore reach above-chance category accuracy without any stimulus
information, by recognising the run from slow drift and predicting that run's
common categories. We tested this route directly (figure~\ref{fig:runid}).

From imagined-window features, the run a trial came from was decoded at 99.5\%,
95.7\% and 97.2\% under the interleaved split (45 classes). Mapping each decoded
run to its most frequent training category gave 39-way accuracies of 14.4\%,
11.9\% and 16.0\%, essentially the values obtained from the true run (14.4\%,
12.3\%, 15.6\%) and bracketing the published 13.88\%, 13.59\% and 14.02\%. The
direct category decoder reached 7.2\%, 6.1\% and 6.4\% against permuted-label
controls of 2.6\%, 3.4\% and 3.7\%. Its predictions agreed with the run route on
13.9--14.4\% of trials, against 3.7--4.1\% expected from the two decoders'
marginal frequencies. In sub-01 it was correct on 22.4\% of the trials where the
run route was correct and on 4.6\% of the others: it behaves like a partial
version of the run route.

Under day-held-out evaluation, the test runs are never seen in training, and run
identity was decoded on 0\% of trials. The direct decoder fell to its control
($-0.35$, $+0.08$ and $+0.21$\pp{} over the fold means). The run route retained
a residual of $+0.3$ to $+1.7$\pp, consistent with neighbouring runs sharing
topics, against $+9$ to $+12$\pp{} under the interleaved split.

The released split therefore admits a stimulus-free route that, by itself, reaches
the published accuracy. This does not show that the published network used this
route, but it removes the need to postulate semantic information to explain the
figure.

\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig_runid.png}
\caption{\textbf{Recording-run identity reproduces the published accuracy.}
Linear models on imagined-window features, sub-01 to sub-03 (S01--S03).
(a)~Accuracy of decoding which of the training runs a trial came from.
(b)~Interleaved split: 39-way accuracy of the run-prior route (decoded run
$\rightarrow$ that run's most frequent training category), the same route given
the true run, the direct category decoder, the training-set majority class and
the permuted-label control; dashed line, published 13.88\%. (c)~Day-held-out
split: the same models, one point per fold (5 per participant), bars at fold
means.}
\label{fig:runid}
\end{figure}

\subsection{What the imagined window carries}""")

# ---------------------------------------------------------------- results: ladder
ed(r"""(10/15, $p = 0.15$). The effect is therefore carried by low frequencies, not by
broadband EMG.""",
r"""(10/15, $p = 0.15$). With $\lambda$ fixed, adding features can lower
performance, so we repeated the comparison with $\lambda$ tuned per arm:
@@ROB_FREQ@@""")
ed(r"""whole-epoch result above is the more reliable frequency comparison.""",
r"""whole-epoch result above is the more reliable frequency comparison. A late
effect is not what passive carryover of a visual response would predict; it is
more consistent with sustained processing that scales with sentence length (for
example, a longer rehearsal or retention load), which we return to in the
Discussion.""")
ed(r"""other two). Paired minus reading-only was +0.48\pp{} (9/15, $p = 0.30$).""",
r"""other two). Paired minus reading-only was +0.48\pp{} (9/15, $p = 0.30$). The
90\% interval of the paired-minus-mispaired difference, +0.24 to +2.89\pp{}
(EEGNet +0.28 to +2.41\pp), excludes zero but not the 2\pp{} smallest effect of
interest: an increment of up to about 3\pp{} cannot be ruled out. @@ROB_NESTED@@""")
ed(between("\\paragraph{Semantic category is at control everywhere.}", "\\paragraph{Capacity is not the limit.}"),
r"""\paragraph{Semantic category is at control everywhere.} Pairwise
classification of the 36 category pairs (4,320 fits), re-run and summarised as
fold means over pairs (15 folds), gave:
\begin{itemize}
\item imagined window +0.57\pp{} (10/15 folds, $p = 0.15$; 90\% CI +0.07 to +1.06);
\item reading window +0.58\pp{} (8/15, $p = 0.50$; $-0.52$ to +1.68);
\item paired minus mispaired +0.14\pp{} (7/15, $p = 0.70$; $-0.83$ to +1.12).
\end{itemize}
No pairwise $p$ value survives Holm correction (all $p_\text{Holm} \ge 0.75$),
and each interval lies inside $\pm 2$\pp. The 39-way task was at control under
day-held-out evaluation with both models: +0.15\pp{} linear (90\% CI $-0.28$ to
+0.58, bounded within 1\pp) and +0.47\pp{} EEGNet ($-0.67$ to +1.60; five folds,
too few to bound). Figure~\ref{fig:equiv}a collects these bounds.

""")
ed(r"""\paragraph{Capacity is not the limit.} The two-branch EEGNet on raw 125\,Hz
epochs improved reading-window length decoding to +14.26\pp{} (10/10 folds),
well beyond the linear model's +9.75\pp{} in the same nested design. The deep
path therefore extracts signal where signal exists (figure~\ref{fig:capacity}).""",
r"""\paragraph{A higher-capacity model did not change the result.} The two-branch
EEGNet on raw 125\,Hz epochs improved reading-window length decoding to
+14.26\pp{} (10/10 folds), well beyond the linear model's +9.75\pp{} in the same
nested design, so the deep path extracts signal where signal exists
(figure~\ref{fig:capacity}).""")
ed(r"""9-way semantic category it was at the 1/9 chance level in every arm: imagined
+0.31\pp, reading $-0.06$\pp, paired minus mispaired $-0.70$\pp.""",
r"""9-way semantic category it was at the 1/9 chance level in every arm: imagined
+0.31\pp, reading $-0.06$\pp, paired minus mispaired $-0.70$\pp. The imagined
and reading intervals lie within $\pm 2$\pp; the paired-minus-mispaired interval
($-2.37$ to +0.97) is too wide to bound. This test covers one model, two
participants and the 9-way task.

\paragraph{Graded semantics: retrieval follows the run, not the sentence.}
Category labels are a coarse probe, so we also regressed window features onto
length-residualised sentence embeddings. In the discovery cohort, the
imagined-window prediction ranked the true sentence above length-matched
test-day alternatives slightly more often than the permuted-target control did:
NRA $+0.012$ (90\% CI $+0.006$ to $+0.017$; 13/15 folds). The same prediction,
however, ranked the \emph{adjacent} trial's sentence equally well: own minus
neighbour $-0.001$ ($-0.006$ to $+0.003$; 7/15 folds). The above-control
retrieval therefore reflects slow, run-local structure shared by neighbouring
trials, not the trial's own sentence. Adding the paired imagined window to
reading gave no more than adding an adjacent trial's window ($+0.002$; $-0.005$
to $+0.009$). The confirmation cohort agreed (imagined vs control $+0.004$, own
minus neighbour $-0.002$). Only reading showed a trial-specific component, in the
confirmation cohort ($+0.005$; 10/12 folds). Every imagined-window retrieval
contrast is bounded within $\pm 0.02$ NRA (figure~\ref{fig:equiv}b). With a
permuted-target control alone, this analysis would have reported a spurious
semantic effect.
""")
ed("\\begin{figure}[p]\n\\centering\n\\includegraphics[width=0.92\\textwidth]{figures/fig2_ladder.png}",
   "\\begin{figure}[tbp]\n\\centering\n\\includegraphics[width=0.92\\textwidth]{figures/fig2_ladder.png}")
ed(r"""others use balanced accuracy. Pairwise intervals treat pair-folds as
independent.}""",
r"""others use balanced accuracy. Pairwise rows are fold means: one value per
participant $\times$ day fold, each averaged over the 36 category pairs.}""")

ed(r"""\label{fig:capacity}
\end{figure}""", r"""\label{fig:capacity}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig_equivalence.png}
\caption{\textbf{Equivalence bounds.} (a)~Category and length-increment effects
(pp) with 90\% intervals across folds; grey ticks, $\pm$ the smallest effect of
interest for each row (1\pp{} for 39-way, 2\pp{} otherwise). Blue: interval
inside the bounds (TOST $p < 0.05$). Rows without fold-level data are derived
from the reported 95\% intervals. (b)~Retrieval of length-residualised LaBSE
embeddings, normalised rank accuracy among length-matched test-day sentences;
grey band, $\pm 0.02$. ``Own $-$ neighbour'' scores the same prediction against
the trial's own and the adjacent trial's sentence.}
\label{fig:equiv}
\end{figure}""")
# ---------------------------------------------------------------- results: repetition
ed(between("\\subsection{Repeated sentences are not more alike than different sentences}", "\\subsection{Confirmation cohort}"),
r"""\subsection{Repetition reliability is weak and participant-specific}

For the 333 within-participant pairs of repeated sentences, we compared the
feature-vector correlation of the two presentations with that of length-matched
pairs of different sentences from the same two runs. Whole-vector correlations
are dominated by run-level spectral profiles, so we computed the comparison on
raw features, after removing each run's mean feature vector, and after
additionally whitening the features: @@ROB_REPEAT@@ This is a weak test, limited to 333 pairs and to the
spectral features used here; it does not show that more repetitions could not
recover a sentence-specific signal.

""")

# ---------------------------------------------------------------- results: confirmation
ed(r"""\caption{\textbf{Pre-registered predictions on the confirmation cohort} (sub-04,""",
   r"""\caption{\textbf{Pre-specified predictions on the confirmation cohort} (sub-04,""")
ed(r"""only weakly or not at all.""",
r"""only weakly or not at all. The reading-window effect is the pipeline's
positive control, so its weakness limits what the confirmation cohort can show.
It coincides with three-fold higher muscle and four- to five-fold higher line
noise in these two participants (section~3.1, supplementary figure~S3). Whether
they also followed a pilot or modified protocol cannot be determined from the
release: their runs follow the same trial timing and stimulus lists, but they
were recorded over six days rather than five and are not described in the
descriptor.""")
ed(r"""of the corpus. The negative finding, no semantic category in either phase, holds
in all five participants.""",
r"""of the corpus. The negative finding, no semantic category in either phase, holds
in all five participants, but in sub-04 and sub-05 it is a weaker test than in
the discovery cohort.""")

# ---------------------------------------------------------------- discussion
ed(between("\\subsection{What Chisco supports}", "\\subsection{Why the semantic signal is absent}"),
r"""\subsection{What Chisco supports}

Chisco is a well-recorded corpus. Its imagined window carries a physical,
stimulus-linked property, sentence length, that survives frequency and timing
controls. That property is roughly twice as strong while the sentence is still
on screen, and its increment beyond the same trial's reading window is small and
not established, although an increment of up to about 3\pp{} is not excluded.
Two accounts fit. Carryover from the reading phase explains the early effect,
because the phase boundary is the instant the reading screen disappears.
Sustained processing that scales with length, such as rehearsal or retention
load, explains why the effect re-emerges late in the window; it need not
involve imagined articulation. The confirmation cohort weakens even this: in
sub-04 and sub-05 the imagined-window length effect is not above control (5/12
folds), and the reading-window effect falls from $+10.5$ to $+2.1$\pp{}
alongside higher muscle and line-noise contamination. The discovery length
figures should be read as an upper bound.

On the semantic targets the corpus was built for, we find nothing in either
phase with either model class. Within the bounds of figure~\ref{fig:equiv},
39-way category decoding in the imagined window is less than 0.6\pp{} above control with the linear model,
pairwise category decoding below 2\pp, and imagined-window retrieval of the
sentence is no better than retrieval of its neighbour. These are statements
about category labels, spectral and RMS features, a compact EEGNet and a linear
embedding regression; they do not exclude semantic information that other
features or much larger models could recover.

\paragraph{The published figure.} In our replicate, the two protocol choices
together account for the whole margin over control. The published network's
own margin is larger: 13.88\% against a 5.52\% baseline. We could not reproduce
it: under its own protocol, the authors' released network stayed below its own
permuted control. Three observations bear on the gap. First, the released split
admits a stimulus-free route, run identity, that reaches 11.9--16.0\% by itself
(section~\ref{sec:runid}). Second, a permuted control reported as a maximum over
31 evaluations is expected to reach about 7\%, so the descriptor's 5.5--5.9\%
baselines are not a like-for-like reference for a maximum-selected figure.
Third, the descriptor's exact configuration is not pinned by the release. The
transformer depth is not fixed by the code, no seed list, checkpoint or training
log is distributed, and nothing records which data version or phase was used for
the published run. We could not recover these, and without them the gap cannot
be attributed. Our claim is therefore limited to what we can show: the published
figure is reachable through leakage alone, and it does not survive day-held-out
evaluation in any model we tested, including the authors' own.

""")
ed(r"""\item \textbf{One presentation per sentence.} Nothing can be averaged per
sentence, and per-sentence reliability cannot be estimated. Our repetition
analysis (section~3.5) suggests that repeating sentences would not by itself
recover a signal.""",
r"""\item \textbf{One presentation per sentence.} Nothing can be averaged per
sentence, and per-sentence reliability cannot be estimated. Our repetition
analysis finds no reproducible sentence-specific pattern in the few repeated
sentences, but it is a weak test and does not show that repetition would fail.""")
ed(between("\\subsection{Limitations}\n\n\\begin{itemize}", "\\end{itemize}\n\n% =========================================================================\n\\section{Conclusion}"),
r"""\subsection{Limitations}

\begin{itemize}
\item Discovery analyses use three participants, with deep and reproduction
analyses on one or two; the confirmation cohort adds two, with the linear
pipeline only, and its positive control is weak.
\item The protocol factorial uses three seeds on one participant.
\item We worked from the released derivatives, which are cleaned separately per
phase. A single ICA fit across phases, re-derived from the raw recordings, would
strengthen the nested comparison.
\item Length was tested on the extremes of the distribution.
\item The released code does not fix the transformer depth, so the published
configuration may differ from both depths we tested.
\item The nested length increment should be read as \emph{not established}, not
as absent: its 90\% interval reaches about 3\pp.
\item The reproduction covers one participant. @@AUTHORS_LIMIT@@
\item The semantic bounds apply to category labels, our features and models, and
a linear embedding regression.
""")
ed(r"""supports decoding of a physical stimulus property in some participants, and
that property is largely inherited from the reading cue; it did not replicate in
a pre-registered confirmation on two further participants. It shows no semantic information in the imagined
window. The published semantic benchmark is a product of two protocol choices,
each insufficient alone.""",
r"""supports decoding of a physical stimulus property in some participants, and
that property is largely inherited from the reading cue; it did not replicate
in a confirmation with pre-specified predictions on two further participants. We
find no trial-specific semantic information in the imagined window, within
equivalence bounds of 1 to 2 percentage points for category decoding. Under the
released interleaved split, recording-run identity alone reaches the published
semantic benchmark, and the benchmark disappears when whole recording days are
held out.""")
ed(between("\\section*{Data and code availability}", "\\section*{Acknowledgements}"),
r"""\section*{Data and code availability}

Chisco: OpenNeuro ds005170 v1.1.2 \citep{ds005170}. Our loader
(\texttt{chisco\_data.py}), audit tables, protocol harness
(\texttt{repro\_protocol.py}, \texttt{repro\_authors.py},
\texttt{authors\_model.py}), the revision analyses (\texttt{p2r\_*.py}) and all
result tables are available at @@CODE_URL@@ (archived at @@CODE_DOI@@).

""")

# ---------------------------------------------------------------- supplement
ed(r"""\includegraphics[width=\textwidth]{figures/figS3_epoch_qc.png}
\caption{\textbf{Epoch quality} (17,770 imagined-phase epochs, sub-01 to sub-03).
Left: median channel SD per trial. Middle: muscle index per run. Right: line-noise
ratio.}""",
r"""\includegraphics[width=\textwidth]{figures/figS3_epoch_qc.png}
\caption{\textbf{Epoch quality in both cohorts} (29,466 imagined-phase epochs,
S01--S05). (a)~Median channel SD per trial. (b)~Muscle index (20--150\,Hz over
1--20\,Hz power) per trial. (c)~50\,Hz line-noise ratio per trial (log scale).
(d)~Run-median muscle index in recording order. Boxes show the interquartile
range and median; whiskers 1.5$\times$IQR; outliers not drawn.}""")
ed(r"""reports the max over \textasciitilde{}31 evaluations. Split alone inflates accuracy 1.75x; both leaks together are needed to clear the control""",
   r"""reports the max over \textasciitilde{}31 evaluations. Both leaks together are needed to clear the control in our replicate; under the interleaved split, run identity alone reaches the published accuracy""")
ed(r"""our length effect peaks in the first 0.5 s.""",
   r"""our length effect is largest at 0.5--1.0 s and again at 2.5--3.0 s.""")
ed("8 & Ft7 & 33", "8 & FT7 & 33")
ed("54 & FP1 & 79", "54 & Fp1 & 79")

ed(r"""\item \textbf{Reproduction.} The authors' network under the published cell for
sub-01 at both transformer depths, with their own permuted-label control at the
released default depth.""",
r"""\item \textbf{Reproduction.} The authors' network, transcribed from their
repository, under the published cell for sub-01 at both transformer depths with
their own permuted-label control, and, at the released default depth, under the
day-held-out split with selection on a held-out half (section~3.3).""")

# ---------------------------------------------------------------- new: EDA subsection before the factorial
ed(r"""\subsection{Two leaks in the published protocol, both necessary}\label{sec:factorial}""",
r"""\subsection{What the corpus looks like before any decoding}\label{sec:eda}

Two structural properties of the release decide how its evaluation behaves, and both can be read
off the stimulus lists and the raw amplitudes without fitting a single model
(figure~\ref{fig:eda}).

\paragraph{Category composition is concentrated within runs.} The 39 categories are spread
unevenly across the 45 runs of each participant. A run holds a median of 29--31 of them and never
all 39 (minimum 15 in the discovery cohort, 12 in sub-05). Within a run, the commonest category accounts for a median 12.8--13.9\% of
trials, against 4.98\% for the largest category measured the same way across all five participants'
trials: a 2.6-fold concentration. Sentence length also varies with category, though weakly ($\eta^2 = 0.033$; 4--18
characters, median 8).

\paragraph{The published accuracy is the size of that concentration.} A rule that knows only which
run a trial came from, and answers with that run's commonest category, scores 14.70\%, 13.26\% and
14.87\% for participants 1--3 (13.81\% and 14.22\% for participants 4 and 5) when each trial is
excluded from the mode it is scored against. Including the trial in its own run's mode, which is
the circular version of the same rule, gives 14.70\%, 14.51\% and 15.61\%. The descriptor reports
13.88\%, 13.59\% and 14.02\%. Either way the published figures sit within about a percentage point
of what the corpus's own composition yields with no stimulus information at all. This is a
statement about the stimulus lists, not about any model; section~\ref{sec:runid} asks whether a
decoder can actually reach that rule from EEG. The closely related values in that section (14.4\%,
12.3\% and 15.6\% from the true run) differ because they take the mode over the training half of
each run only, and are computed on the phase-matched analysis trials rather than on every trial of
the release.

\paragraph{Recordings drift, so run identity is recoverable.} Channel-amplitude profiles are most
similar for runs recorded close together and grow steadily less similar with separation: mean
correlation falls from 0.60--0.73 for adjacent runs to 0.46--0.64 for runs 20 or more apart, and
same-day pairs exceed different-day pairs in every participant. A split that interleaves training
and test trials therefore places, next to every test trial, training trials recorded minutes
earlier and in nearly the same amplitude state.

Taken together these two facts predict the result of section~\ref{sec:runid} before any decoder is
trained: drift makes the run identifiable, and the run carries about 13\% of the category label.

\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig_eda.png}
\caption{\textbf{Corpus structure and recording drift, before any decoding.} Participants
S01--S05; boxes show the interquartile range and median, whiskers 1.5$\times$IQR, outliers not
drawn. (a)~Distinct categories present in each run, against the 39 of the corpus. (b)~Share of each
run's trials belonging to that run's commonest category, against the largest class measured the
same way across all five participants' trials (4.98\%). (c)~Accuracy of answering each trial with its own run's commonest category, computed with that
trial excluded from the mode (open markers show the circular version that includes it), against the
descriptor's reported values for participants 1--3. (d)~Similarity of per-run channel-amplitude
profiles as a function of how many runs apart they were recorded (Pearson $r$ on log RMS across the
122 EEG channels).}
\label{fig:eda}
\end{figure}

\subsection{Two leaks in the published protocol, both necessary}\label{sec:factorial}""")

# ------------------------------------------- new: inter-class / intra-class similarity
ed(r"""\subsection{Two leaks in the published protocol, both necessary}\label{sec:factorial}""",
r"""\subsection{Inter-class and intra-class similarity}\label{sec:interintra}

The concentration described above has a direct consequence for any
representational analysis of this corpus. If the imagined window carried
category information, two trials of the same category should have more similar
feature vectors than two trials of different categories. We tested that
directly, without fitting a model, and the test turns out to be a worked example
of the corpus's confound (figure~\ref{fig:interintra}).

\paragraph{Procedure.} For every category with at least 30 trials we drew 150
same-category trial pairs and measured the Pearson correlation between their
1830-dimensional band-power vectors; the intra-class minus inter-class
difference $\Delta r$ is reported as a mean over categories with a 95\%
$t$ interval across the 39 categories. The fold is the unit of replication
everywhere else in this paper (section~\ref{sec:eval}); here it is the
category, because the measure is defined per category and not per fold. Each same-category pair was then compared in two
ways. Without a control, the comparison pair is any different-category pair.
With the control, the comparison pair is drawn to have the \emph{same number of
runs between its two trials} and a matched absolute sentence-length difference,
so that the two pairs are equally far apart in the recording. We ran this on raw
$z$-scored features, on features with the per-run mean removed, and on run-centred
features whitened by a Ledoit--Wolf estimate of the feature covariance.

\paragraph{Without a control the class structure is clear.} On raw features in
the imagined window, $\Delta r$ is positive for all five participants, from
$+0.003$ to $+0.016$, and its interval excludes zero for four of the five. Taken
at face value this is exactly the result a reader would expect of a corpus that
carries semantic category information.

\paragraph{It is recording separation.} Same-category trials are not distributed
like different-category trials along the recording: their median separation is 11
runs against 13, and the excess is concentrated in the first few runs
(figure~\ref{fig:interintra}b). Pair similarity meanwhile falls monotonically
with separation, from $+0.06$ to $+0.13$ for trials in the same or adjacent runs
to $-0.03$ to $-0.08$ for trials 40 or more runs apart
(figure~\ref{fig:interintra}a). Weighting the measured decay by the difference
between the two separation distributions --- that is, asking what $\Delta r$
would be if run separation were the \emph{only} thing that differed between
same- and different-category pairs --- accounts for 50 to 68\% of the observed
$\Delta r$ in four of the five participants.

Matching the comparison pair on run separation removes the effect. $\Delta r$
then ranges from $-0.004$ to $+0.002$, its interval includes zero for all five
participants, and the sign is no longer consistent across them. After run
centring and whitening it is smaller than $0.0007$ in magnitude everywhere. The
reading window behaves the same way: positive and significant for two of five
participants without a control, null for all five once separation is matched and
the features whitened.

\paragraph{What this does and does not show.} This is a blunt measure. It is an
unweighted correlation across all 1830 features, so it is insensitive to the
low-dimensional discriminative directions that a trained classifier can find,
and it should not be read as a decoding result: the reading window, where the
sentence is on screen and sentence length decodes far above control
(figure~\ref{fig:ladder}), is null on this measure too. What it does
establish is that the class structure visible in the uncontrolled contrast, in
both windows, is recording separation rather than category membership, and that
a representational analysis of this corpus that does not match on recording
separation will recover the corpus's run structure and report it as semantics.

\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig_interintra.png}
\caption{\textbf{Inter-class versus intra-class similarity in the imagined
window.} (a)~Mean Pearson correlation between the band-power vectors of two
trials, against the number of runs separating them. (b)~Difference between the
run-separation distribution of same-category pairs and that of different-category
pairs; positive values mean an excess of same-category pairs at that separation.
(c)~Intra-class minus inter-class similarity under three comparisons: a
different-category pair drawn at random; one drawn with the same run separation
and a matched sentence-length difference; and the same matched pair after the
per-run mean is removed and the features are whitened. Points are means over the
39 categories, bars the 95\% $t$ interval across categories.}
\label{fig:interintra}
\end{figure}

\subsection{Two leaks in the published protocol, both necessary}\label{sec:factorial}""")

# ---------------------------------------------------------------- remove the pre-specification framing
ed(r"""out entirely during discovery and used them as a confirmation cohort. The
predictions were written into the project's analysis notes before either
participant was loaded, and the discovery pipeline was then applied without
change (section~\ref{sec:confirm}). No time-stamped public registration exists,
so we call these predictions \emph{pre-specified} rather than pre-registered.""",
r"""out entirely during discovery: no analysis in sections~\ref{sec:eda}
to~\ref{sec:runid} touched them. We then applied the discovery pipeline to them
without change (section~\ref{sec:confirm}) --- the same features, folds,
classifier, regularisation and controls, with no parameter retuned and no arm
added or dropped. That the pipeline was fixed is checkable from the released
code; we make no claim about when any expectation was recorded.""")
ed(r"""\item \textbf{A confirmation with pre-specified predictions} on the two
released participants that the descriptor does not describe, analysed only after
the predictions were fixed.""",
r"""\item \textbf{A held-out replication} on the two released participants that
the descriptor does not describe, analysed once with the discovery pipeline
applied unchanged.""")
ed(r"""\item \textbf{Confirmation cohort} (sub-04 and sub-05, six day folds each, 12
folds in total). Five predictions were fixed in advance (table~\ref{tab:confirm}):
imagined-window length exceeds its control (H1); the reading-window length effect
exceeds the imagined-window effect (H2); paired minus mispaired is not
significant (H3); pairwise semantic category is not above control in the imagined
window (H4) or beyond reading (H5). Each is a one-sided sign test over the 12
folds at $\alpha = 0.05$.""",
r"""\item \textbf{Confirmation cohort} (sub-04 and sub-05, six day folds each, 12
folds in total). The five comparisons that carry the discovery findings were
repeated (table~\ref{tab:confirm}): whether imagined-window length exceeds its
control (C1); whether the reading-window length effect exceeds the
imagined-window effect (C2); whether paired minus mispaired is significant (C3);
and whether pairwise semantic category is above control in the imagined window
(C4) or beyond reading (C5). Each is a one-sided sign test over the 12 folds at
$\alpha = 0.05$.""")
ed(r"""\caption{\textbf{Pre-specified predictions on the confirmation cohort} (sub-04,
sub-05; 12 day-held-out folds; one-sided sign test over folds). Effects are
balanced-accuracy differences in percentage points. For H4 and H5 the fold value
is the mean over the 36 category pairs. Discovery values are the matching rungs of
figure~\ref{fig:ladder}.}""",
r"""\caption{\textbf{The five discovery findings, repeated on the held-out cohort}
(sub-04, sub-05; 12 day-held-out folds; one-sided sign test over folds). Effects
are balanced-accuracy differences in percentage points. For C4 and C5 the fold
value is the mean over the 36 category pairs. Discovery values are the matching
rungs of figure~\ref{fig:ladder}. ``Replicates if'' states the outcome that would
carry the discovery result over; it is a reading rule for the table, not a claim
about when it was written.}""")
ed(r""" & Prediction & Supports paper if & Discovery & Confirmation & Folds $>0$ & $p$ \\""",
r""" & Discovery finding & Replicates if & Discovery & Confirmation & Folds $>0$ & $p$ \\""")

ed(r"""In two further participants analysed with pre-specified predictions, the
semantic null replicated, but the length effect and the reading-window positive
control were weak, and muscle contamination was about three times higher.""",
r"""Applied unchanged to the two further released participants, the pipeline
reproduced the semantic null, but the length effect and the reading-window
positive control were weak there, and muscle contamination was about three times
higher.""")
ed(r"""in a confirmation with pre-specified predictions on two further participants.""",
r"""when the same pipeline was applied to two further participants.""")
ed(r"""H1 & Imagined-window length exceeds control""", r"""C1 & Imagined-window length exceeds control""")
ed(r"""H2 & Reading-window length effect exceeds imagined-window effect""", r"""C2 & Reading-window length effect exceeds imagined-window effect""")
ed(r"""H3 & Paired minus mispaired (length) & n.s.\ and $<$ H1""", r"""C3 & Paired minus mispaired (length) & n.s.\ and $<$ C1""")
ed(r"""H4 & Pairwise semantic category, imagined window""", r"""C4 & Pairwise semantic category, imagined window""")
ed(r"""H5 & Pairwise semantic, paired minus mispaired""", r"""C5 & Pairwise semantic, paired minus mispaired""")
ed(r"""H4 and H5 are both supported.""", r"""Both semantic comparisons replicate.""")
ed(r"""$p = 0.81$; sub-04
$+1.03$, sub-05 $+2.39$), so H1 fails.""", r"""$p = 0.81$; sub-04
$+1.03$, sub-05 $+2.39$), so C1 does not replicate.""")
ed(r"""is not significant ($+0.41$\pp, $p =
0.19$; H2 fails).""", r"""is not significant ($+0.41$\pp, $p =
0.19$), so C2 does not replicate either.""")
ed(r"""$p = 0.073$), as predicted, but it is larger than H1, so the second half of H3
also fails.""", r"""$p = 0.073$), as in discovery, but it is larger than C1, so the
second half of C3 does not hold.""")

ed(r"""\noindent\textbf{Approach.} We audited the released recordings, labels and
code. We decomposed the released evaluation protocol,""",
r"""\noindent\textbf{Approach.} We audited the released recordings, labels and
code, and characterised the corpus structure and the recording drift before
fitting any model. We decomposed the released evaluation protocol,""")
ed(r"""\item \textbf{An audit of the release} that documents eight defects and
recovers the undocumented channel order of the preprocessed files from the
authors' own preprocessing code.""",
r"""\item \textbf{An audit of the release} that documents eight defects and
recovers the undocumented channel order of the preprocessed files from the
authors' own preprocessing code.
\item \textbf{A descriptive characterisation} of category composition within
runs and of amplitude drift between them, which together predict the published
accuracy without any decoding, and an inter-class versus intra-class similarity
analysis showing that the apparent class structure of the corpus is recording
separation.""")


# ================= review response: consistency of reported numbers =================
ed(r"""uniform (2.56\%), prior-matched (2.95\%) and majority-class (4.83\%) reference
levels.""",
r"""uniform (2.56\%), prior-matched (2.98\%) and majority-class (4.94\%) reference
levels, computed on the phase-matched discovery trials these models are scored
on. Two related figures appear elsewhere and refer to different populations:
4.89\% is the largest category among the 6,567 unique sentences of the corpus
definition, and 4.98\% is the largest category per presentation across all five
participants' trials. We name the population wherever the number appears.""")
ed(r"""close to the 4.83\% majority class. This is the expected behaviour of a""",
   r"""close to the 4.94\% majority class. This is the expected behaviour of a""")
ed(r"""sizes 42-323 sentences; majority class 4.83\%, uniform 2.56\%""",
   r"""sizes 41-321 sentences; largest category 4.89\% of the 6,567 unique sentences, uniform 2.56\%""")
ed(r"""(majority class 4.83\% vs uniform 2.56\%)""",
   r"""(majority class 4.94\% of the scored trials vs uniform 2.56\%)""")
ed(r"""Folds have unequal sizes; no single run holds all 39 categories (minimum 17),""",
   r"""Folds have unequal sizes; no single run holds all 39 categories (minimum 15 in
sub-01 to sub-03, 12 across all five),""")
ed(r"""C2 & Reading-window length effect exceeds imagined-window effect & $p<0.05$ & -- & $+0.41$""",
   r"""C2 & Reading-window length effect exceeds imagined-window effect & $p<0.05$ & $+5.54$ & $+0.41$""")
ed(r"""C4 & Pairwise semantic category, imagined window & n.s. & $+0.9$""",
   r"""C4 & Pairwise semantic category, imagined window & n.s. & $+0.57$""")
ed(r"""C5 & Pairwise semantic, paired minus mispaired & n.s. & $-0.1$""",
   r"""C5 & Pairwise semantic, paired minus mispaired & n.s. & $+0.14$""")

ed(r"""\subsection{Evaluation protocol}""", r"""\subsection{Evaluation protocol}\label{sec:eval}""")

ed(r"""the 1,249-trial validation set holds 5.84\% of it, more than the 4.83\%""",
   r"""the 1,249-trial validation set holds 5.84\% of it, more than the 4.89\%""")


# ------------------- review response: pairwise category, run-structure controls -------------------
ed(r"""\paragraph{Semantic category is at control everywhere.} Pairwise""",
   r"""\paragraph{Semantic category is small and not trial-specific.} Pairwise""")
ed(r"""No pairwise $p$ value survives Holm correction (all $p_\text{Holm} \ge 0.75$),
and each interval lies inside $\pm 2$\pp.""",
r"""No pairwise $p$ value survives Holm correction (all $p_\text{Holm} \ge 0.75$),
and each interval lies inside $\pm 2$\pp. The imagined-window interval excludes
zero, so we do not call this effect absent; we bound it below about 1.1\pp{} and
report that it fails the test we specified. Two controls show that what is left
is not trial-specific semantics.

\paragraph{The same margin is available without any EEG.} Section~\ref{sec:eda}
showed that categories are concentrated within runs, so a model that knows only
where a trial sits in the recording has access to part of the category label. We
therefore repeated the whole pairwise sweep with the 1,830 EEG features replaced
by two numbers --- the global run index and the position within the run --- and
nothing else, keeping the folds, classifier, regularisation and permuted-label
control identical. This stimulus-free model scored $+1.18$\pp{} over its control
(9/15 folds, 90\% CI $-0.40$ to $+2.75$; per participant $+0.91$, $+1.49$,
$+1.13$\pp), which is larger than the imagined window's margin. Under this
protocol a margin of one percentage point is what the corpus's own structure
yields, and the semantic effect does not exceed it.

\paragraph{The predictions are not about the trial.} Scoring the same
imagined-window model against the \emph{adjacent} trial's category instead of the
trial's own gave $+1.04$\pp{} (8/15 folds, $-0.24$ to $+2.31$; per participant
$+0.08$, $+1.17$, $+1.86$\pp) --- as large as scoring it against the correct
category. A decoder reading a trial's semantic content would lose accuracy when
graded against its neighbour; this one does not. The same signature appears in
the length test (adjacent mispairing) and in retrieval (own minus neighbour), and
it points to the same cause: structure shared by neighbouring trials. In the
re-run used for these controls, which draws an independent permutation for the
control arm, the imagined-window margin itself was $+0.52$\pp{} (8/15 folds,
$-0.58$ to $+1.63$), so the interval that excludes zero above is not stable
across control draws either.""")


# ------------------- review response: equivalence bounds in the confirmation cohort -------------
ed(r"""\begin{tabularx}{\textwidth}{@{}lLlrrrl@{}}
\toprule
 & Discovery finding & Replicates if & Discovery & Confirmation & Folds $>0$ & $p$ \\""",
r"""\begin{tabularx}{\textwidth}{@{}lLlrrrll@{}}
\toprule
 & Discovery finding & Replicates if & Discovery & Confirmation & Folds $>0$ & $p$ &
Bounded \\""")

ed(r"""& $+4.95$ (14/15) & $+1.71$ & 5/12 & 0.81 \\""",
   r"""& $+4.95$ (14/15) & $+1.71$ & 5/12 & 0.81 & No \\""")

ed(r"""& $+5.54$ & $+0.41$ & 8/12 & 0.19 \\""",
   r"""& $+5.54$ & $+0.41$ & 8/12 & 0.19 & No \\""")

ed(r"""& $+1.57$ (11/15) & $+2.55$ & 9/12 & 0.073 \\""",
   r"""& $+1.57$ (11/15) & $+2.55$ & 9/12 & 0.073 & No \\""")

ed(r"""& $+0.57$ & $-1.21$ & 4/12 & 0.93 \\""",
   r"""& $+0.57$ & $-1.21$ & 4/12 & 0.93 & No \\""")

ed(r"""& $+0.14$ & $+0.28$ & 6/12 & 0.61 \\""",
   r"""& $+0.14$ & $+0.28$ & 6/12 & 0.61 & Yes \\""")


ed(r"""\paragraph{Reading.} The one positive finding of the discovery cohort,""",
r"""\paragraph{Equivalence, not non-significance.} A sign test that fails to reach
significance is weak evidence for a null, especially here: with 12 folds and a
reading-window positive control that is itself weak in these two participants,
non-significance is close to guaranteed. We therefore also computed the
equivalence bound for every criterion against the same smallest effects of
interest used in discovery (2\pp). Only C5 is bounded: paired minus mispaired
for semantic category, $+0.32$\pp{} with a 90\% interval of $-0.96$ to $+1.60$
($p_\text{TOST} = 0.019$). C4 is close but does not clear the bound
($-1.21$\pp, $-2.25$ to $-0.17$, $p_\text{TOST} = 0.099$), and the three length
criteria have intervals several percentage points wide (C1 $-1.48$ to $+4.90$;
C2 $-4.90$ to $+5.72$; C3 $+0.60$ to $+4.50$). The confirmation cohort therefore
shows that the discovery findings do not reappear, but it does not by itself
bound the semantic effects to the same precision the discovery cohort does; that
bound rests on the 15 discovery folds (figure~\ref{fig:equiv}). The last column
of table~\ref{tab:confirm} records this for each criterion.

\paragraph{Reading.} The one positive finding of the discovery cohort,""")

ed(r"""``Replicates if'' states the outcome that would
carry the discovery result over; it is a reading rule for the table, not a claim
about when it was written.}""",
r"""``Replicates if'' states the outcome that would
carry the discovery result over. The last column reports whether the confirmation
effect is bounded within $\pm 2$\pp{} by a two-one-sided-test interval.}""")
ed(r"""were not touched during discovery. The semantic null replicated; the length
effect did not.""",
r"""were not touched during discovery. The semantic null replicated and the length
effect did not, but only one of the five criteria is bounded by an equivalence
test on 12 folds.""")

# --------------- review response: run identity in the confirmation cohort ---------------
ed(r"""The released split therefore admits a stimulus-free route that, by itself, reaches
the published accuracy.""",
r"""\paragraph{The same route works in the held-out cohort.} We repeated this
analysis unchanged on sub-04 and sub-05. Run identity was decoded at 99.1\% in
both under the interleaved split, and the run-prior route reached 14.49\% and
13.99\% (true run 14.82\% and 13.77\%), against direct category decoders of
5.75\% and 5.80\% over controls of 3.91\% and 3.64\%. The route therefore
reaches the published range in two participants who took no part in finding it.
Under day-held-out evaluation run identity fell to 0\% by construction --- no
test run appears among the training classes --- and the direct decoder returned
to its control ($-0.18$\pp{} in sub-04, 3 of 6 folds; $+0.73$\pp{} in sub-05, 5
of 6), with the run-prior route retaining $+0.25$ and $+0.34$\pp. This is the
sanity check behind our reading of the confirmation cohort's below-control
semantic scores (section~\ref{sec:confirm}): run-specific associations are
strongly available under the interleaved split in these two participants and
absent when days are held out.

The released split therefore admits a stimulus-free route that, by itself, reaches
the published accuracy.""")
ed(r"""Under day-held-out evaluation, the test runs are never seen in training, and run
identity was decoded on 0\% of trials.""",
r"""Under day-held-out evaluation, run identity cannot be decoded at all, because no
test run appears among the training classes.""")

# --------------- review response: expected maximum measured, not assumed ---------------
ed(r"""Taking the maximum over 31 evaluations adds the rest: for 31
independent binomial draws at 5.84\% on 1,249 trials, the expected maximum is
7.2\% (5th--95th percentile 6.7--7.9\%).""",
r"""Taking the maximum over 31 evaluations adds the rest. Treating the evaluations
as 31 independent binomial draws at 5.84\% on 1,249 trials puts the expected
maximum at 7.2\% (5th--95th percentile 6.7--7.9\%), but successive evaluations
of one training run are correlated, so that figure is an upper bound. We
therefore measured the inflation directly on our own runs. Across the twelve
permuted-label trainings reported in this paper, each evaluated 18 to 33 times,
the maximum exceeded the mean of its own trajectory by 1.24 to 2.09\pp{} (mean
1.71\pp), with a lag-1 autocorrelation between evaluations of $-0.32$ to
$+0.81$ (mean $+0.30$); the matching real-label runs gained 1.02\pp{} on
average. The published control sits 1.45\pp{} above the 5.84\% class prior of
its validation set, inside the measured range. Selection over evaluations of
this size is therefore enough to produce the reported control, whether it is
estimated from the independent-draw bound or from correlated trajectories of
the same length.""")

# --------------- review response: the recorded EMG channel ---------------
ed(r"""\paragraph{A higher-capacity model did not change the result.}""",
r"""\paragraph{The recorded muscle channel does not carry it.} The raw recordings
include an EMG channel that the authors' preprocessing discards
(table~\ref{tab:audit}). We extracted, for all 225 runs and 32,540 trials, the
log RMS of that channel in the reading, imagined and rest windows and its
20--150\,Hz over 1--20\,Hz power ratio, and merged them into the analysis set by
stimulus-list position (26,050 of 26,909 analysis trials matched;
figure~\ref{fig:emg}). Three results follow.

First, sentence length is almost uncorrelated with imagined-window EMG, and the
sign is not consistent across participants ($r = +0.036$, $-0.059$, $-0.015$,
$-0.006$, $-0.073$ for S01--S05). Second, a classifier given the four EMG
summaries and nothing else decodes short against long sentences at exactly its
permuted-label control: $+0.02$\pp{} in discovery (2/15 folds, 95\% CI $-0.13$
to $+0.17$) and $+0.06$\pp{} in the confirmation cohort (1/12, $-0.07$ to
$+0.20$). Third, regressing the EMG covariates out of every spectral feature,
with the regression fitted on training trials only, leaves the length effect
where it was: $+1.82 \rightarrow +2.13$\pp{} in discovery and
$+2.23 \rightarrow +1.02$\pp{} in the confirmation cohort, both changes well
inside the fold-to-fold spread. (These three arms share one trial set and one
set of folds, so they are comparable with each other; the discovery value is not
the nested, $\lambda$-tuned estimate quoted above.) Recorded muscle activity is
therefore not the route by which sentence length is decodable, which is what our
own checklist asks of a length claim.

The same channel does corroborate the cohort difference. Its high- over
low-frequency power ratio has a median of 0.10--0.20 in S01--S03 and 9.63 and
5.08 in S04 and S05 --- 25 to 95 times higher, measured on a channel no part of
the preprocessing or of our scalp muscle index touches
(figure~\ref{fig:emg}a).

\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig_emg.png}
\caption{\textbf{The recorded EMG channel against the sentence-length effect.}
(a)~Per-trial ratio of 20--150\,Hz to 1--20\,Hz power in the discarded EMG
channel, imagined window, all 225 runs; boxes show the interquartile range and
median, whiskers 1.5$\times$IQR, outliers not drawn, log scale. (b)~Short
against long sentence decoding minus its permuted-label control, under
day-held-out folds, for imagined-window EEG features, the same features after
the EMG covariates are regressed out, and the EMG summaries alone. Bars are 95\%
$t$ intervals across folds (15 discovery, 12 confirmation).}
\label{fig:emg}
\end{figure}

\paragraph{A higher-capacity model did not change the result.}""")



# ================= review response: editorial pass =================
ed(r"""this can only make our
reproduction more conservative.""",
   r"""this removes a source of leakage from
our reproduction, though it does not bound the result in one direction.""")
ed(r"""accounts for 50 to 68\% of the observed
$\Delta r$ in four of the five participants.""",
r"""accounts for 50 to 68\% of the observed
$\Delta r$ in four of the five participants. In the fifth (S03) it over-predicts:
separation alone would give $+0.0055$ against an observed $+0.0034$, which is the
same conclusion in a stronger form.""")
ed(r"""\item \textbf{No timing lock.} Recall is self-paced across 3.3\,s with no onset
marker, so any transient component arrives at a different latency on each trial
and averages out.""",
r"""\item \textbf{No timing lock.} The recall phase has a marked onset, but nothing
marks when inner speech within it begins or ends. Recall is self-paced across
3.3\,s, so any transient component arrives at a different latency on each trial
and averages out.""")
ed(r"""\item \textbf{Spatial scale.} Volume conduction limits scalp EEG to
centimetre-scale summed activity, whereas semantic distinctions are thought to be
carried by finer-grained distributed patterns.""",
r"""\item \textbf{Spatial scale.} Volume conduction limits scalp EEG to
centimetre-scale summed activity. Where internal speech has been decoded
reliably it has been from populations of single neurons
\citep{wandelt2024internal} or high-density intracortical arrays
\citep{willett2023speech, metzger2023neuroprosthesis}, at a spatial scale the
scalp does not resolve. We do not claim this rules out a scalp-recordable
correlate, only that the paradigm offers no reason to expect one.""")
ed(r"""Most EEG
imagined-speech studies classify a handful of words, phonemes or short phrases
\citep{nieto2022tol}.""",
r"""Invasive recordings have decoded attempted and inner speech at high rates
\citep{willett2023speech, metzger2023neuroprosthesis, wandelt2024internal}.
Most EEG imagined-speech studies, by contrast, classify a handful of words,
phonemes or short phrases \citep{panachakel2021covert}; \citet{nieto2022tol}
is representative of the corpora available.""")
ed(r"""8 & Use fixed-length windows; zero-padding to stimulus-dependent lengths encodes
length in the input \\""",
r"""8 & Use fixed-length windows; zero-padding to stimulus-dependent lengths encodes
length in the input (this one comes from our companion analysis of a
repetition-design corpus, not from Chisco) \\""")
ed(r"""\item \textbf{A factorial decomposition of the published protocol}, with
repeated seeds, that measures how much of our replicate's margin each leak
contributes.
\item \textbf{A direct test of the leakage mechanism}: a decoder that sees only
which recording run a trial came from, scored against the published figure.
\item \textbf{A re-run of the authors' own network} under their exact settings.""",
r"""\item \textbf{A factorial decomposition of the published protocol}, with
repeated seeds, that measures how much of our replicate's margin each protocol
choice contributes, together with a direct test of the mechanism: a decoder that
sees only which recording run a trial came from, scored against the published
figure, and a re-run of the authors' own network under their exact settings.""")
ed(r"""Here we re-analyse Chisco under a protocol designed against both concerns. We
make seven contributions:""",
r"""Here we re-analyse Chisco under a protocol designed against both concerns. We
make five contributions:""")

# ------------------- review response: back matter, per-participant table, title -------------------
ed(r"""\title{Evaluation leakage explains the semantic benchmark of the Chisco
imagined-speech EEG corpus: a controlled re-analysis}""",
r"""\title{Evaluation leakage can account for the semantic benchmark of the Chisco
imagined-speech EEG corpus: a controlled re-analysis}""")
ed(r"""\section*{Acknowledgements}
We thank the Chisco authors for releasing their recordings, derivatives and code openly, which made this re-analysis possible.""",
r"""\section*{Acknowledgements}
We thank the Chisco authors for releasing their recordings, derivatives and code
openly, which made this re-analysis possible. We did not contact them before
submission; every judgement in this paper rests on the public release and on the
code we have released alongside it.

\section*{Funding}
\pending{funding statement}

\section*{Author contributions}
N.S. designed and performed the analyses, wrote the software and drafted the
manuscript. N.G. supervised the work and revised the manuscript. Both authors
approved the final version.

\section*{Conflict of interest}
The authors declare no competing interests.

\section*{Ethics}
This is a secondary analysis of a public, de-identified dataset (OpenNeuro
ds005170), released by its authors under an open licence. No new data were
collected and no additional ethical approval was required.

\section*{Per-participant summaries}
The pooled sign tests in the Results treat day folds as exchangeable across
participants, which they are not. Table~\ref{tab:perparticipant} therefore gives
the per-participant fold mean and the number of folds above control for every
contrast on which a pooled test is reported, so a reader can see whether a
pooled result rests on one participant.

\begin{table}[h]
\centering
\caption{\textbf{Per-participant fold means for the pooled contrasts}
(discovery cohort, day-held-out, 5 folds per participant). Each cell is the mean
difference from the matched control and, in brackets, the number of folds above
it.}
\label{tab:perparticipant}
\footnotesize
\begin{tabularx}{\textwidth}{@{}Llrrr@{}}
\toprule
Contrast & Unit & S01 & S02 & S03 \\
\midrule
@@PERPART@@
\bottomrule
\end{tabularx}
\end{table}""")

# ------------------- review response: trial sets, late length, Table S1 tone -------------------
ed(r"""\paragraph{It does not accumulate over the window.}""",
r"""\paragraph{Which trials each length estimate uses.} The length figures above
are not interchangeable, because the nesting and the frequency controls require
different trial sets. The full-epoch imagined-window estimate ($+4.95$\pp) uses
every day-held-out trial with a usable imagined window. The nested estimates
($+1.57$\pp{} paired minus mispaired, and the tuned-$\lambda$ frequency values)
use the 16,509 trials matched by stimulus-list position across the two phases,
because a nested arm needs both windows of the same trial. The reading estimate
($+10.49$\pp) uses the same matched set over the final 3.302\,s of the reading
window. The EEGNet estimates use two participants and 10 folds rather than three
and 15. Each number in figure~\ref{fig:ladder} is labelled with its arm, and the
fold counts in that figure identify the design.

\paragraph{A late effect need not mean retention.} At the trained pace of
220\,ms per character, a sentence longer than about 15 characters cannot be
fully recalled within the 3.302\,s window, while a short one finishes early. An
effect in the 2.5--3.0\,s bin can therefore separate trials that have finished
recalling from trials that are still going, which is not the same as a retention
or rehearsal load. We cannot distinguish the two here, because nothing in the
release marks when recall ends.

\paragraph{It does not accumulate over the window.}""")
ed(r"""Of 26 testable statements in the descriptor (supplementary table~\ref{tab:audit}):""",
r"""The verdicts below describe the descriptor's text against what the released
files contain, not the recordings or the people who made them: ``contradicted''
means the two disagree, and in several cases the release is the richer of the
two. Of 26 testable statements in the descriptor (supplementary
table~\ref{tab:audit}):""")
