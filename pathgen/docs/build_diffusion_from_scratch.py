"""Build a diffusion-only textbook from fundamentals to our conditional model.

Reuses layout and verified core sections from the sibling implementation guide.
No model, clinical data, training or evaluation is executed.
"""
from pathlib import Path
import ast,re
SOURCE=Path(__file__).with_name('build_diffusion_guide.py')
original=SOURCE.read_text()
exec(compile(original.split('story.append(Spacer(1,65))')[0],str(SOURCE),'exec'))
OUT=ROOT/'docs/diffusion_from_scratch_to_advanced.pdf'
chapter=0
original_page=page
def page(title):
    global chapter
    chapter+=1
    original_page(f'{chapter}. '+re.sub(r'^\d+\.\s*','',title))

story.append(Spacer(1,50))
story.append(Paragraph('Diffusion models<br/>from scratch to advanced',styles['TitleX']))
p('A step-by-step introduction, followed by the exact ECG/labs-conditioned CXR embedding model implemented in this project.')
story.append(Spacer(1,20))
table(['Read this to understand','What the guide explains'],[
 ('Foundations','Vectors, Gaussian noise, variance, distributions and conditional generation'),
 ('Mathematics','Forward corruption, training targets, reverse sampling and worked examples'),
 ('Architecture','Timestep embedding, cross-attention, residuals and the 1024-wide denoiser'),
 ('Learning','Noise losses, chain-rule gradients, Adam updates and validation'),
 ('Evaluation','Paired feature metrics, common-mean references and failure diagnostics'),
 ('Advanced concepts','Score interpretation, velocity prediction, loss weighting and self-conditioning'),
], [142,345])
note('<b>Scope:</b> this PDF is about the diffusion generator. It is not a guide to the downstream finding classifier. Our output is a 1024-value feature vector, not a synthesized radiograph.')
p('Beginner sections use small numerical examples before introducing equations. Later sections distinguish standard diffusion theory, what our current code implements, and alternatives that have not been implemented.')
p('Prepared 28 November 2026. Existing code is the source of implementation details. This document does not claim that the present generator reconstructs real CXR features accurately.')

original_page('How to study this guide')
sub('First pass: intuition')
p('Read the first seven chapters without trying to memorize equations. Focus on the difference between a known clean target, an artificially corrupted target, and a completely new generated sample.')
sub('Second pass: mechanics')
p('Follow one admission through preprocessing, normalization, one training batch, gradient flow and a complete reverse trajectory. Track the tensor shapes and identify which quantities are sampled, fixed or learned.')
sub('Third pass: critical understanding')
p('Work through the numerical example and loss derivative. Then study why low noise loss is not enough, how conditioning dependence can be tested, and how advanced parameterizations change the objective and sampler together.')
table(['Part','Topics'],[
 ('Foundations','Prediction versus generation; vectors; Gaussian noise; conditional distributions'),
 ('Forward process','Noise schedule; Markov transitions; cumulative corruption; direct sampling'),
 ('Current model','Targets, encoders, normalization, two conditioning tokens, time and attention'),
 ('Training','One batch, L1/MSE, gradients, accumulation, epochs and checkpoints'),
 ('Inference','Posterior mean, random variance, final-step handling, three-sample averaging'),
 ('Assessment','Similarity, reconstruction errors, mean references, sampling drift'),
 ('Advanced','Score matching, velocity targets, preconditioning, self-conditioning, latent diffusion'),
], [115,372])
p('Equation notation is written in plain text, such as alpha_bar and eps_hat, for reliable copying and PDF rendering. A notation table appears before the implementation-specific mathematics.')

page('What problem does a generative model solve?')
p('Ordinary supervised prediction often maps an input to one answer: for example, ECG and labs to a finding probability. A generative model learns how to produce samples with the structure of a target dataset. Conditional generation additionally uses available information to guide which samples it produces.')
formula('Ordinary prediction:        inputs -> estimate\nUnconditional generation:   random noise -> sample\nConditional generation:     random noise + condition -> sample')
p('In this project, the target samples are CXR embeddings extracted by JF Healthcare. The condition consists of ECG/lab embeddings. The generator learns relationships from paired training admissions, not by looking up an unseen patient\'s real CXR.')
sub('Why begin with noise?')
p('Sampling from an easy distribution such as a standard Gaussian is simple. Diffusion learns a sequence of small transformations from that easy distribution toward the more structured target distribution. The random starting point enables different outputs for the same condition.')
sub('What is learned?')
p('The trainable network estimates how to denoise a state at a specified corruption level. A mathematical sampling procedure uses that estimate repeatedly. Network architecture and sampling equations are different parts of the model and both must be correct.')
note('A neural network does not invent a new patient measurement. It learns patterns from paired data and uses them to infer possible target representations. Unknown or weakly determined details remain uncertain.')

page('Vectors, dimensions and feature space')
p('An embedding is an ordered list of numbers. Its dimension is the number of entries. In our case one admission has 1024 CXR feature values. The order is fixed by the encoder; feature 5 always refers to the same output channel, but does not have an assigned clinical name.')
formula('Toy embedding:        z = [0.2, 1.0, 0.0, 0.6]\nActual CXR embedding: z = [z[0], z[1], ..., z[1023]]\nBatch of B embeddings: shape [B,1024]')
p('An embedding vector can have a direction and a length. Cosine similarity compares directions, while numerical reconstruction error also reacts to differences in magnitude. Two parallel vectors can have cosine 1 even if one is ten times larger.')
sub('Pooled representations')
p('JF processes an image into a spatial feature map. Global average pooling averages each channel over image locations. The result summarizes image features while discarding explicit spatial layout. There is no image decoder in our diffusion pipeline.')
sub('What a model width means')
p('Input dimension and hidden width are separate ideas. Our clean/noisy target always has 1024 coordinates. The first experiment used hidden width 256; the current experiment uses hidden width 1024. A 256-wide final feature pathway cannot freely predict every possible 1024-dimensional noise direction.')
p('Reducing the clean target to a learned latent space before adding noise would be a different design. It is not the same as adding 1024-dimensional noise and then forcing its prediction through a smaller hidden representation.')

page('Gaussian noise, mean and variance')
p('A standard Gaussian random variable has mean 0 and variance 1. Samples may be negative or positive. The distribution is concentrated near zero but has no finite upper or lower limit. Drawing Gaussian noise means sampling random values from this distribution.')
formula('eps ~ Normal(0,1)             # scalar noise\neps_vector ~ Normal(0,I)      # independent noise coordinates\nE[eps] = 0\nVar(eps) = 1\nStd(eps) = sqrt(Var(eps)) = 1')
p('I denotes the identity covariance matrix. Independent added noise does not mean the underlying real CXR features are independent. The clean embedding channels may be strongly correlated.')
sub('Variance is not standard deviation')
formula('If eta ~ Normal(0,1):\n  a * eta has variance a^2.\nTo add noise with variance v:\n  use sqrt(v) * eta, not v * eta.')
p('This distinction matters in reverse sampling. Our corrected implementation multiplies random noise by the square root of the posterior variance. Multiplying by the variance itself would give the wrong random spread.')
sub('A batch does not share one noise value')
p('For [B,1024] targets, torch.randn_like creates one sampled value for each of the B x 1024 coordinates. Values are independent draws; the timestep is one sampled integer per admission. Repeated random seeds can make draws reproducible, but the model still learns from many different noisy examples.')
note('Zero mean describes the distribution, not a promise that every sampled vector has exactly zero average. Likewise, a finite vector\'s empirical variance will not be exactly one.')

page('Conditional generation and ambiguity')
p('Our desired distribution can be written p(CXR embedding | ECG, labs). The condition narrows possible CXR representations but generally cannot determine every coordinate exactly. Different CXRs can be compatible with similar ECG and lab measurements.')
formula('Training pairs: (ECG_A, labs_A, CXR_embedding_A), ...\nInference: only ECG_A and labs_A are supplied.\nOutput: a sample from the learned conditional distribution.')
p('The generator must learn both shared structure and how the output should vary with the condition. An unconditional model could generate plausible average CXR features while ignoring patient-specific measurements. That would not satisfy the research goal.')
sub('Why sampling quality and paired reconstruction differ')
p('A plausible conditional sample need not exactly match the one observed CXR for a patient. Paired MAE measures agreement with that particular target, while distributional generation concerns the range of plausible targets. For finding prediction, retaining relevant clinical information is another distinct requirement.')
sub('Why averaging samples can help or hurt')
p('Averaging independent generated vectors can reduce random error in an estimate of a conditional mean. But the resulting mean can suppress variations or lie between distinct plausible cases. Whether it improves prediction or reconstruction must be measured.')
note('A low reconstruction score does not by itself identify the cause: poor optimization, a faulty sampler, weak conditioning, or genuinely unavailable information can all contribute. Our current generator first needs to beat simple numerical references reliably.')

page('The forward process as a Markov chain')
p('Forward diffusion corrupts a clean target using known Gaussian transitions. It is called a Markov chain because each next noisy state depends only on the immediately previous state, not the entire history.')
formula('Mathematical indexing on this page: t = 1,...,T\nx_0 = clean standardized embedding\nalpha_t = 1 - beta_t\nx_t = sqrt(alpha_t) * x_(t-1) + sqrt(beta_t) * eps_t\neps_t ~ Normal(0,I)')
p('beta_t is the transition noise variance. The square-root coefficients control how much signal and random variation are retained. Shrinking the old state while adding noise avoids simply adding unbounded variance at every step.')
sub('Cumulative signal retention')
formula('alpha_bar_t = alpha_1 * alpha_2 * ... * alpha_t\nx_t = sqrt(alpha_bar_t)*x_0 + sqrt(1-alpha_bar_t)*eps')
p('The second equation produces the correct marginal distribution at a selected timestep in one operation. It does not recreate a particular stored sequence of all earlier noise draws; it samples an equivalent state at that corruption level.')
p('At large t, alpha_bar becomes small and the state is approximately Gaussian noise. For our 1000-step linear schedule the remaining signal coefficient is small, which motivates starting reverse sampling from a standard Gaussian approximation.')
note('The code uses indices k=0,...,999 instead of t=1,...,1000. Its k=0 is already a slightly corrupted state. The final reverse step from k=0 returns a clean estimate.')

page('A worked numerical denoising example')
p('Use one scalar coordinate to make the mechanics visible. Real embeddings have 1024 coordinates, but the same forward equation applies to every coordinate.')
formula('Clean standardized value: x_0 = 2.0\nCumulative alpha_bar = 0.64\nKnown sampled noise: eps = -1.0\n\nx_t = sqrt(0.64)*2.0 + sqrt(0.36)*(-1.0)\n    = 0.8*2.0 - 0.6\n    = 1.0')
p('The denoiser sees x_t=1.0, the timestep and the condition. It does not see eps=-1.0 as an input. Suppose it predicts eps_hat=-0.8.')
formula('Noise residual = eps_hat - eps = 0.2\nL1 = 0.2\nMSE = 0.04\nMixed scalar loss = 0.5*(0.2 + 0.04) = 0.12\n\nEstimated clean value:\nx0_hat = (x_t - sqrt(1-alpha_bar)*eps_hat)/sqrt(alpha_bar)\n       = (1.0 - 0.6*(-0.8))/0.8 = 1.85')
p('The noise error is 0.2, but the clean-coordinate error is 0.15 in this example. They are related through the schedule and are not numerically identical.')
sub('Why the timestep matters')
formula('x0_hat - x_0 = -sqrt((1-alpha_bar)/alpha_bar)*(eps_hat-eps)')
p('When alpha_bar is very small, converting noise error into a clean estimate amplifies it. This is one reason an average noise loss can hide weaknesses that matter to generation. A poorly estimated clean vector at a very noisy step is not itself a final sample; the remaining trajectory also matters.')

# Reuse the source-verified core explanations, with newly numbered chapters.
tree=ast.parse(original)
starts=[]
for node in tree.body:
 if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='page':
  starts.append((node.value.args[0].value,node.lineno-1))
lines=original.splitlines(True)
sections={}
for i,(title,start) in enumerate(starts):
 end=starts[i+1][1] if i+1<len(starts) else next(j for j in range(start,len(lines)) if lines[j].startswith('def footer('))
 sections[title]=''.join(lines[start:end])
selected=[
 '3. Data, preprocessing and cached targets',
 '4. Normalization and notation',
 '5. Forward diffusion: adding known noise',
 '6. A complete training batch, in order',
 '7. Conditioning and diffusion timestep',
 '8. Inside the 1024-wide denoiser',
 '9. Training errors and their significance',
 '10. How backpropagation reaches each encoder',
 '11. Optimizer, accumulation and epochs',
 '12. Validation and checkpoint selection',
 '13. Reverse diffusion: generation from noise',
 '14. Three samples and inference cost',
 '15. Comparing generated and real embeddings',
 '16. Understanding the training-mean reference',
]
for title in selected:
 exec(compile(sections[title],str(SOURCE),'exec'))

page('Why noise prediction can learn denoising')
p('Under a pure squared-error noise objective, the optimal prediction at a given noisy input and condition is the conditional mean of the added noise. The network learns a predictable component of the random corruption by learning how clean data and conditions are structured.')
formula('Pure-MSE optimum:\neps_hat(x_t,t,c) = E[eps | x_t,t,c]')
p('The model is not expected to recover every randomly added noise value perfectly when many clean targets could explain the same noisy observation. There can be irreducible ambiguity even for an ideal predictor.')
sub('Connection to scores: an advanced interpretation')
p('A score is the gradient of a log density with respect to the current noisy vector. For Gaussian corruption, the conditional noisy-data score can be expressed through the optimal noise predictor:')
formula('score(x_t,t,c) = grad_(x_t) log p_t(x_t | c)\n              = -E[eps | x_t,t,c] / sqrt(1-alpha_bar_t)')
p('This explains why a network trained against added noise can guide sampling toward structured data. It learns a statistical denoising direction rather than memorizing the random-number generator.')
note('This conditional-mean/score statement applies directly to the pure-MSE optimum. Our implemented L1/MSE mixture favours a different compromise in general; it should not automatically be described as optimizing the identical pure score-matching estimator.')
p('Diffusion is more than ordinary regression because its predictor is evaluated at many corruption levels and repeatedly used during sampling. Nevertheless, every training batch is still a supervised learning problem with a known sampled target.')

page('Advanced prediction targets: eps, x0 and v')
p('Noise prediction is one parameterization, not the only possible output. Some models predict the clean target directly; others predict a velocity-like combination. The loss weighting and sampler must match the chosen parameterization.')
table(['Target','Definition','Clean-vector conversion'],[
 ('Noise eps','Added Gaussian noise','x0_hat = (x_t - b*eps_hat)/a'),
 ('Clean data x0','Standardized clean vector','x0_hat is the network output'),
 ('Velocity v','v = a*eps - b*x0','x0_hat = a*x_t - b*v_hat'),
], [72,159,256])
formula('a = sqrt(alpha_bar_t)\nb = sqrt(1-alpha_bar_t)\na^2 + b^2 = 1\nFor v prediction: eps_hat = b*x_t + a*v_hat')
p('The velocity conversion avoids dividing the clean estimate by a small a. That can improve numerical conditioning in suitable training/sampling setups. It does not guarantee better reconstruction for our data or remove uncertainty in the condition.')
sub('What is implemented now?')
p('Our current code predicts eps using a mixed L1/MSE loss. Neither direct x0 prediction nor velocity prediction is implemented. Changing only the output interpretation at inference would be incorrect; the model must be trained with the corresponding target.')
p('If experimenting, start with the same data and validation protocol and evaluate complete generated embeddings. A lower numerical loss under a new parameterization cannot be directly compared with the old loss because the targets and scales changed.')

page('Advanced design: preconditioning and self-conditioning')
sub('Noise-dependent preconditioning')
p('A denoiser may combine a scaled noisy input with a scaled learned correction. Input, output and skip scales can depend on noise level. This can make learning easier across noise levels with very different signal magnitudes.')
formula('Conceptual clean-estimate form:\nD(x, sigma, c) = c_skip(sigma)*x\n              + c_out(sigma)*F(c_in(sigma)*x, sigma, c)')
p('This is a family of designs, not an instruction to add x arbitrarily to eps_hat. The scales, prediction target, loss and solver must agree. Our existing residuals are inside the hidden feature pathway; they are not a full EDM preconditioning implementation.')
sub('Self-conditioning')
p('The denoiser can also receive a previous estimate of the clean vector as an additional input. Training exposes it to such estimates, often obtained in a preliminary no-gradient prediction. At inference, a previous step\'s clean estimate can be reused.')
formula('Without self-conditioning: eps_hat = F(x_t,t,c)\nWith self-conditioning:    eps_hat = F(x_t,t,c,previous_x0_hat)')
p('Training must define what happens when no prior estimate is available. The extra input should not expose the true target as an inference shortcut. Detached preliminary estimates avoid unintentionally backpropagating through an extra expensive generation history.')
note('Neither preconditioning nor self-conditioning is implemented in our present generator. Both are research options. They require a new controlled training run and independent validation, not just a new evaluation flag.')

page('Advanced design: representation and objective choices')
sub('Intentional latent diffusion versus a hidden bottleneck')
p('One alternative is to compress <b>clean</b> CXR vectors to a lower-dimensional latent space, add noise in that space, generate latent vectors, then decode to 1024 values. The diffusion target and noise dimension would both be the latent dimension. This differs from the original 1024-noise-to-256-hidden bottleneck.')
p('Any compression model must be fitted on training data only and checked for reconstruction quality before diffusion. Lost finding information cannot be recovered simply by making generation accurate in the compressed space.')
sub('Timestep weighting')
p('Different noise levels can generate conflicting or unequal learning signals. Min-SNR weighting is one published strategy for balancing them. Its exact weighting depends on the prediction target. It should be applied to unreduced per-example losses, not a scalar that has already averaged unrelated timesteps together.')
sub('Exponential moving average of weights')
p('An EMA keeps a slowly updated copy of model weights for evaluation. It can stabilize evaluation in some settings, but it does not correct an invalid objective or sampler. Our code currently evaluates ordinary checkpoint weights, not EMA weights.')
sub('More direct objectives')
p('An auxiliary clean-embedding reconstruction term or finding-aware supervision would explicitly encourage properties beyond noise prediction. These are not currently part of Stage 1. A clean-vector term needs care at high noise because division by a small signal coefficient amplifies errors.')
p('A generator trained for numerical reconstruction and a generator trained to preserve finding predictions answer related but different questions. New objectives should be described accurately rather than reported as unchanged replication of PathGen.')

page('Diagnostics: what to inspect before retraining')
for title,body in [
 ('Timestep-specific errors','Use fixed validation examples and fixed noise draws to measure L1/MSE at early, middle and late noise levels. Compare with simple zero-noise predictions and report variation across examples.'),
 ('Reverse-chain trace','Log mean, standard deviation, norm and estimated clean-vector magnitude at selected reverse steps. Compare final raw vectors with real-target ranges. Noisy states need not match clean values.'),
 ('Conditioning shuffles','Keep random draws and real targets fixed while reassigning ECG/lab conditions to other admissions. Correct pairing should improve appropriate reconstruction or prediction metrics, not merely change outputs.'),
 ('Small training-subset fit','Check whether the model can learn a small set of paired training admissions. Good training fit without validation fit suggests generalization issues. Failure even on fixed denoising examples points toward implementation or optimization.'),
 ('Matched versus mean references','The constant training-mean vector can score highly because real features share structure. Evaluate whether generated vectors add patient-specific information instead of merely recovering a generic shape.'),
]:sub(title);p(body)
p('These checks are diagnostics, not guaranteed performance improvements. They help choose whether to change architecture, conditioning, representation, loss or solver. All model selection should use validation data; a repeatedly inspected test set should not guide hyperparameter search.')

page('Reading the code from first principles')
table(['File in pathgen','Read it for'],[
 ('Utils/normalization.py','What standardized and raw vectors mean'),
 ('Models/diffusion.py','Schedule, batched corruption, loss and reverse transition'),
 ('Models/conditioning.py','ECG/lab projections and modality tokens'),
 ('Models/denoiser.py','Timestep embedding, cross-attention, transformer and noise output'),
 ('Modules/diffusion_lit.py','One training step, validation draws, optimizer groups'),
 ('Stage1_Diffusion.py','Initialization, checkpoint selection and resume behaviour'),
 ('Evaluate_Diffusion.py','Complete generation and three-sample averaging'),
 ('Utils/metrics.py','Exact evaluation definitions and aggregation'),
], [213,274])
sub('Useful questions to answer while reading')
p('Which tensors have gradients? Where is random noise drawn? Does the loss compare noise or clean targets? Is a timestep an ECG time index? Where does the model get the real CXR during training? Can sampling run without that target? Are normalization values fitted on training data only? Does the code clamp a signed state?')
sub('Common misconceptions')
p('A diffusion timestep is not an epoch. A lower noise loss is not a reconstruction percentage. Three samples are three candidate vectors for one admission, not three real CXRs. Conditioning can be ignored unless evidence shows it helps. Same seed does not make different batch configurations identical experiments.')
p('A full reverse chain is not unrolled through the training graph in our current epsilon-prediction training. The single randomly sampled training step provides a gradient update; complete sampling is an evaluation operation with gradients disabled.')

page('Check your understanding')
for q,a in [
 ('Why can we train at one sampled timestep?','The closed-form forward marginal directly creates a valid noisy target at that selected corruption level. Sampling timesteps covers the training objective across noise levels over many updates.'),
 ('Why does ECGFounder receive gradients?','The predicted noise depends on attention to condition tokens, which depend on ECGFounder outputs. The chain rule therefore reaches its parameters.'),
 ('Why does JF not receive gradients?','Its frozen outputs were cached beforehand. There is no differentiable target-extraction graph inside Stage 1.'),
 ('Why not clamp all negative values?','Standardized targets and Gaussian states legitimately contain negatives. Arbitrary intermediate clipping changes the diffusion process.'),
 ('Why can validation loss be lower than training?','Validation disables dropout and uses end-of-epoch weights. Training uses active dropout and changing weights. Differences in noise draws also matter.'),
 ('Why is a constant mean reference useful?','It reveals how much similarity is explained by common feature structure without individualized conditioning.'),
]:sub(q);p(a)

page('Sources and boundaries of this tutorial')
p('<b>Implementation authority:</b> the current files under Research/pathgen are the source for architecture, schedules, gradients and evaluation behaviour. This tutorial was prepared on 28 November 2026 and should be updated if the code changes. It explains the generator, not the downstream prediction experiments.')
p('<b>DDPM:</b> Ho, Jain and Abbeel, Denoising Diffusion Probabilistic Models (2020). <link href="https://arxiv.org/abs/2006.11239" color="#216783">arxiv.org/abs/2006.11239</link>. Standard Gaussian forward process and epsilon-prediction sampling background.')
p('<b>PathGen:</b> Dey et al., Generating crossmodal gene expression from cancer histopathology improves multimodal AI predictions. <link href="https://doi.org/10.1038/s41467-025-66961-9" color="#216783">DOI: 10.1038/s41467-025-66961-9</link>. Reference repository: <link href="https://github.com/Samiran-Dey/PathGen" color="#216783">github.com/Samiran-Dey/PathGen</link>. Its implementation inspired our conditional transformer and mixed loss; our inputs, target and several numerical details differ.')
p('<b>EDM:</b> Karras et al., Elucidating the Design Space of Diffusion-Based Generative Models (2022). <link href="https://arxiv.org/abs/2206.00364" color="#216783">arxiv.org/abs/2206.00364</link>. Reference for preconditioning and modular solver/network choices.')
p('<b>Velocity parameterization:</b> Salimans and Ho, Progressive Distillation for Fast Sampling of Diffusion Models (2022). <link href="https://arxiv.org/abs/2202.00512" color="#216783">arxiv.org/abs/2202.00512</link>. Background for alternative prediction parameterizations and distillation; progressive distillation is not implemented here.')
p('<b>Self-conditioning:</b> Chen, Zhang and Hinton, Analog Bits (2022). <link href="https://arxiv.org/abs/2208.04202" color="#216783">arxiv.org/abs/2208.04202</link>. Published self-conditioning technique; the original task differs from CXR embeddings.')
p('<b>Timestep weighting:</b> Hang et al., Efficient Diffusion Training via Min-SNR Weighting Strategy (2023). <link href="https://arxiv.org/abs/2303.09556" color="#216783">arxiv.org/abs/2303.09556</link>. Published motivation for balancing learning across timesteps.')
note('Published improvements in image generation do not guarantee improvement for our data. The current system is a research generator of feature vectors and has not demonstrated reliable recovery of the missing CXR modality.')

def footer(canvas,doc):
 canvas.saveState();w,h=A4
 canvas.setStrokeColor(colors.HexColor('#CFD9E3'));canvas.line(49,41,w-49,41)
 canvas.setFont('Body',8);canvas.setFillColor(colors.HexColor('#62768A'))
 canvas.drawString(49,28,'Diffusion from scratch | Conditional CXR feature generation | 28 Nov 2026')
 canvas.drawRightString(w-49,28,str(doc.page));canvas.restoreState()
SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=54,leftMargin=54,topMargin=48,bottomMargin=57,
 title='Diffusion from scratch to advanced: conditional CXR feature generation',
 author='Research project documentation').build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
