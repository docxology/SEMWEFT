# What a semantic map can recover {#sec:intro}

Take a path through two crowded regions and play it backwards. A camera that counts visits assigns the same value to every pixel in both films. An observer who records directed transitions can distinguish the films immediately. The same question arises when the visited points are internal states of a language model. A high-density region may contain contexts with opposing next-token preferences. Conversely, an extreme preference can occupy a region the model seldom visits. One needs a sampling measure, a prediction to interpret, and an ordering of observations before assigning meaning to a bright spot.

SEMWEFT takes three measurements on the same states. The first is probability mass per unit displayed coordinate. The second is the conditional mean of a specified continuation contrast in natural log-odds. The third is directed traffic between cells. The choice of coordinates matters for all three. A direction with little variance can distinguish two concepts, whereas an axis carrying substantial variance can predominantly encode a repeated syntactic frame. Ethayarajh measured anisotropy and contextual variation across language-model layers [@ethayarajh2019]. Park, Choe, and Veitch gave conditions under which concept directions admit a causal interpretation [@park2024]. Here the semantics of a plotted contrast come from a named pair of model outputs and a controlled corpus.

The process has several clocks. Token position orders prefixes within a passage. At a fixed position, block depth orders hidden states under one set of weights. Across training, the weights change while a probe can stay fixed. Across prospective edits, a model changes an artifact that it then rereads with frozen weights. A sequence of public source revisions supplies a historical ordering. Each clock has observations that can be compared directly and others that require alignment. Taking an average across clocks would erase the distinction between learning to read a file and reading a changed file.

Our experimental order follows what can be checked. First recover known mixture modes, then recover exactly known changes of frame and order. Next measure the discarded component of a real language model's predictions. Finally intervene on model training and on the environment that supplies a later prompt. The historical case illustrates how to apply the same measurements when alternate histories are unavailable. The layer experiment then follows matched token contrasts through the frozen decoder and the seed replication revisits the intervention under fresh initializations [@sec:depth-study; @sec:seed-replication].

::: {.definition #def:experimentstate title="Observation identity"}
An observation specifies the model and weights, input prefix, positional index, layer, and readout. An experimental comparison also specifies which of these stayed fixed and which changed.
:::

::: {.proposition #prop:orientation title="Orientation and occupation"}
Reversing a finite path while reversing its segment durations preserves every smoothed occupation value and negates every smoothed current vector. Adding a curve in the kernel of a linear chart preserves both displayed fields.
:::

The two claims in [@prop:orientation] have different witnesses in [@fig:direction]. Opposite arrows expose reversal. Even those arrows cannot distinguish the two fiber lifts. The constructions and their hypotheses appear in [@eq:occupation], [@eq:current], and [@eq:lift]. The ontology in [@tbl:ontology] fixes the identity of the quantities compared.
