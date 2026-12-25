"""Build an implementation-specific teaching PDF. Does not run any model."""
from pathlib import Path
import csv, textwrap
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image, Preformatted, KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/diffusion_model_explained.pdf'
FONTS=Path('/usr/share/fonts/truetype/dejavu')
for name,file in [('Body','DejaVuSans.ttf'),('Bold','DejaVuSans-Bold.ttf'),('Mono','DejaVuSansMono.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FONTS/file)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Bold',italic='Body',boldItalic='Bold')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyX',fontName='Body',fontSize=10.2,leading=15.1,spaceAfter=9,textColor=colors.HexColor('#23384B')))
styles.add(ParagraphStyle(name='TitleX',fontName='Bold',fontSize=25,leading=32,spaceAfter=18,textColor=colors.HexColor('#15344D')))
styles.add(ParagraphStyle(name='H1X',fontName='Bold',fontSize=19,leading=25,spaceAfter=16,textColor=colors.HexColor('#15344D')))
styles.add(ParagraphStyle(name='H2X',fontName='Bold',fontSize=11.7,leading=16,spaceBefore=9,spaceAfter=7,textColor=colors.HexColor('#216783')))
styles.add(ParagraphStyle(name='SmallX',fontName='Body',fontSize=8.4,leading=12,spaceAfter=7,textColor=colors.HexColor('#52677B')))
styles.add(ParagraphStyle(name='CellX',fontName='Body',fontSize=8.5,leading=12,textColor=colors.HexColor('#23384B')))
styles.add(ParagraphStyle(name='CodeX',fontName='Mono',fontSize=8.8,leading=12.8,spaceAfter=10,backColor=colors.HexColor('#EEF3F8'),borderPadding=9))
story=[]
def p(s):story.append(Paragraph(s,styles['BodyX']))
def sub(s):story.append(Paragraph(s,styles['H2X']))
def formula(s):
 s='\n'.join(textwrap.fill(line,width=89,replace_whitespace=False) for line in s.splitlines())
 story.append(Preformatted(s,styles['CodeX']))
def table(headers,rows,widths=None):
 data=[[Paragraph('<b>'+escape(str(x))+'</b>',styles['CellX']) for x in headers]]
 data += [[Paragraph(escape(str(x)),styles['CellX']) for x in row] for row in rows]
 t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E2EDF5')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#8EA8BC')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F7F9FC')])]))
 story.extend([t,Spacer(1,12)])
def page(title):
 if story:story.append(PageBreak())
 story.append(Paragraph(title,styles['H1X']))
def note(s):
 t=Table([[Paragraph(s,styles['BodyX'])]],colWidths=[487])
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#ECF5F1')),('BOX',(0,0),(-1,-1),.6,colors.HexColor('#BCD9CD')),('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),10),('TOPPADDING',(0,0),(-1,-1),9)]))
 story.extend([t,Spacer(1,10)])

story.append(Spacer(1,65))
story.append(Paragraph('How our conditional<br/>diffusion model works',styles['TitleX']))
p('A detailed guide to generating pooled CXR embeddings from ECG and laboratory measurements')
story.append(Spacer(1,20))
table(['Scope','Current implementation'],[
 ('Generation target','One 1024-dimensional JF Healthcare CXR embedding per admission'),
 ('Conditioning','Pretrained ECGFounder, fine-tuned jointly; lab encoder trained from scratch'),
 ('Denoiser','Width 1024; three transformer blocks; eight attention heads'),
 ('Learning objective','Equal mixture of L1 and MSE on added Gaussian noise'),
 ('Inference requirement','Real ECG and labs; no real CXR image or embedding'),
 ('Document date','27 November 2026'),
], [125,362])
p('This guide explains the code currently in Research/pathgen and the separate synthesis_test experiment. It distinguishes implemented behaviour, observed results, and hypotheses that remain unproven.')
note('<b>Central distinction:</b> training predicts noise at randomly selected diffusion steps. Inference runs a complete reverse chain. Better noise loss is encouraging, but is not proof of accurate CXR reconstruction or useful clinical prediction.')
p('No training, full clinical inference, or test evaluation was run to create this document. Recorded scores are read from existing experiment outputs.')

page('Reading map')
entries=[('1','The research question and the three stages'),('2','Architecture and tensor dimensions'),('3','Data alignment, preprocessing and cached targets'),('4','Feature normalization and notation'),('5','What forward diffusion does'),('6','A complete training batch, in order'),('7','ECG/lab conditioning and timestep encoding'),('8','Inside the conditional denoiser'),('9','Noise losses and their significance'),('10','Backpropagation through every trainable branch'),('11','Optimizer steps, accumulation and epochs'),('12','Validation, early stopping and checkpoints'),('13','Reverse diffusion, step by step'),('14','Three generated samples and inference cost'),('15','How generated vectors are compared with real vectors'),('16','The training-mean reference and interpretation traps'),('17','What our two runs actually showed'),('18','Finding prediction: original and synthesis-only experiments'),('19','What comes from PathGen; what we changed'),('20','Diagnostics, commands, glossary and source map')]
for n,t in entries:p('<b>'+n+'.</b> '+t)
p('Notation uses readable names such as alpha_bar and eps to avoid ambiguity in exported equations. Equations describe the current code, rather than all possible diffusion-model variants.')

page('1. Research question and training stages')
p('The goal is to predict 14 CheXpert findings when a real chest X-ray is unavailable. ECG and lab measurements are available. During generator training, paired real CXRs teach the model a representation of what that unavailable modality looks like in feature space.')
p('The generated output is <b>not an image</b>. It is a vector with 1024 learned feature values. A feature index is an encoder channel, not a named disease, pixel coordinate, or fixed anatomical structure.')
sub('Stage 1: learn generation')
p('A frozen JF Healthcare DenseNet-121 encoder converts a real CXR to a pooled target vector. ECGFounder and the lab encoder provide conditioning. Noise is added to the normalized target. The denoiser learns to predict that noise. The diffusion loss jointly trains ECGFounder, the lab encoder, conditioning projections and denoiser.')
sub('Stage 2: learn finding prediction')
p('In the main experiment, all encoders are frozen. A separate fusion classifier is trained using real ECG, real lab and real CXR embeddings. Diffusion is not called during classifier training. During proposed inference, generated CXR embeddings replace real ones in that same classifier.')
sub('Separate synthesis_test experiment')
p('A new classifier is trained on synthesized CXR embeddings only. It does not receive ECG or lab vectors directly. ECG/labs are used upstream to generate its input. This tests whether generated features can support finding prediction after the classifier adapts to their distribution.')
note('Using the same <b>training patients</b> in both stages is allowed. Patient separation between training and validation/test must remain intact. The generator can still overfit its training admissions; reusing training data does not eliminate that risk.')
p('The current work studies missing-modality prediction. It does not establish that all ECG/lab measurements precede the CXR or that the method forecasts future disease. Such a temporal claim needs a separately verified timestamp protocol.')

page('2. Architecture and tensor dimensions')
story.append(Image(str(ROOT/'Figs/pathgen_ecg_labs_cxr_architecture.png'),width=487,height=353))
table(['Quantity','Shape','Meaning'],[
 ('ECG input after adapter','[B, 12, 5000]','12 leads; 10 seconds at 500 Hz'),
 ('Lab values + observed mask','[B, 100]','50 values and 50 indicators'),
 ('ECG pooled / lab embeddings','[B,1024] / [B,256]','Outputs before conditioning projections'),
 ('Condition tokens','[B,2,1024]','One projected token per available modality'),
 ('Clean target / noisy target','[B,1024]','Normalized real vector / corrupted vector'),
 ('Denoiser query','[B,1,1024]','One pooled CXR target token'),
 ('Predicted noise','[B,1024]','One estimate per target coordinate'),
], [142,112,233])
p('B is the current forward-pass batch size. These shapes describe the width-1024 experiment. The lab encoder still emits 256 values; its projection expands those to the 1024-wide conditioning space. The final finding classifier input dimensions do not change with denoiser width.')

page('3. Data, preprocessing and cached targets')
p('SYMILE-MIMIC supplies 10,000 training and 750 validation admissions in this setup. Inputs are stored as NPY arrays; CSV metadata supplies admission IDs and labels. The loader verifies that array IDs and CSV rows have identical ordering before pairing modalities. The train and validation patient IDs are checked for overlap.')
sub('CXR target preparation: Prepare_CXR.py')
p('Stored CXRs are [3,320,320] and ImageNet normalized. The adapter reverses that normalization, clips/rounds pixels to 8-bit, converts to grayscale, and applies the JF checkpoint-era transform: histogram equalization, RGB float conversion, aspect-preserving resizing/padding to 512, Gaussian blur, then (pixel - 128)/64. SYMILE\'s earlier resize/crop cannot be undone.')
p('JF DenseNet-121 runs in evaluation mode with gradients disabled. Its final backbone feature map is globally averaged over spatial locations, producing 1024 numbers. Original FPA/classification components are not used to produce this target. The saved train.pt and val.pt include pooled features, IDs and provenance. Preparing them is inference, not training.')
sub('ECG and labs during Stage 1')
p('The ECG adapter reorders aVL/aVF, applies 50 Hz notch filtering, 0.67-40 Hz bandpass filtering and median-baseline removal, then record-level z-score normalization. ECGFounder is a pretrained Net1D residual CNN; its original classifier is replaced by identity. All backbone parameters are fine-tuned.')
p('Labs use 50 percentile values and 50 observed indicators. In these files, 1 means observed and 0 means missing. Missing values are set to zero while retaining the mask. The encoder is Linear(100,512), LayerNorm, GELU, Linear(512,256). It starts randomly. The copied DAE decoder is not part of this loss or training graph.')
note('The 14 clinical labels do not supervise Stage 1. Its target is the paired CXR embedding, not finding labels. Test arrays are not opened by target preparation or Stage 1 training.')

page('4. Normalization and notation')
p('Raw JF channels can have different scales and many zero values. We standardize each of the 1024 target features using the training embeddings only. This gives a more consistent numerical scale for Gaussian noise.')
formula('mu[j] = mean of training CXR feature j\ns[j]  = max(population_std(training feature j), 0.0001)\nx_clean[j] = (z_real[j] - mu[j]) / s[j]\nz_generated[j] = mu[j] + s[j] * x_generated[j]')
p('The mean and scale are registered model buffers. They move with the model and are stored in its checkpoint. Validation, test and inference reuse them; they do not fit new statistics. The lower bound on scale avoids division by zero for constant channels.')
table(['Symbol','Definition'],[
 ('z_real','Raw pooled JF embedding extracted from a real CXR'),
 ('x_clean','Standardized clean generation target'),
 ('eps','Gaussian noise sampled during training; known target for noise prediction'),
 ('eps_hat','Noise predicted by the trainable denoiser'),
 ('c','Two conditioning tokens derived from ECG and labs'),
 ('beta[k]','Noise schedule at code index k'),
 ('alpha[k]','1 - beta[k]'),
 ('alpha_bar[k]','Product of alpha[0] through alpha[k]'),
 ('theta / phi','Denoiser parameters / conditioning-encoder parameters'),
], [112,375])
p('<b>Indexing:</b> the implementation uses k = 0,...,999. The clean vector is kept separate; x_noisy at index 0 already contains a small amount of noise. In mathematical descriptions that use t = 1,...,T, t corresponds to k+1. Do not mistake code index 0 for a completely noiseless training input.')

page('5. Forward diffusion: adding known noise')
p('A linear schedule contains 1000 beta values from 0.0001 to 0.02. These are per-step noise variances, not probabilities of hiding a modality. Their cumulative effect gradually erases the target vector.')
formula('beta = linspace(0.0001, 0.02, T=1000)\nalpha[k] = 1 - beta[k]\nalpha_bar[k] = product(alpha[0:k+1])\n\nx_noisy = sqrt(alpha_bar[k]) * x_clean\n          + sqrt(1 - alpha_bar[k]) * eps\neps ~ Normal(0, I)')
p('At early steps, the first coefficient is close to one, so much of the real embedding remains. At late steps, the noise coefficient dominates and the clean signal is faint. The timestep tells the denoiser which corruption level it is facing.')
sub('Why training does not simulate all 1000 forward steps')
p('The closed-form expression constructs the selected noisy state directly from the clean vector. For each admission, training independently samples one integer k and one noise vector eps. It does not loop through 1000 forward or reverse states before computing that batch\'s loss.')
sub('Batch broadcasting')
p('For a batch of B admissions, k has shape [B]. Selected schedule coefficients are reshaped to [B,1], then multiplied by [B,1024] vectors. Each admission therefore gets its own noise level without mixing values between patients.')
note('The added noise is freshly sampled and is known exactly during training. The model is asked to predict this noise, not to guess an unavailable clinical label or an image pixel.')
p('Schedules are computed in float64 and stored as float32 buffers. The actual default runtime uses 32-bit floating point. No trainable parameters are hidden inside the schedule.')

page('6. A complete training batch, in order')
for title,body in [
 ('1. Read paired admissions','Load ECG and labs, plus the aligned cached real CXR vectors. Batch shuffling changes training order; it does not create arbitrary modality pairs.'),
 ('2. Encode available modalities','ECGFounder produces [B,1024]. The lab MLP produces [B,256]. Both are differentiable and trainable in Stage 1.'),
 ('3. Build conditioning','Separate linear projections and learned modality IDs create two tokens [B,2,1024]. They are retained as two tokens instead of averaging them into one.'),
 ('4. Construct the diffusion target','Standardize the real CXR vector using training mean/scale. Sample one timestep per admission and Gaussian noise of shape [B,1024]. Construct x_noisy directly.'),
 ('5. Predict the noise','The denoiser receives x_noisy, k and the two condition tokens. It outputs eps_hat with shape [B,1024].'),
 ('6. Compute one scalar objective','Calculate mean absolute and mean squared noise errors over every coordinate of the batch, then average the two losses.'),
 ('7. Backpropagate','Autograd computes gradients through the denoiser, attention, projections, ECGFounder and lab encoder. Cached targets and JF have no gradient path.'),
 ('8. Update when accumulation is complete','Lightning accumulates gradients if configured, then Adam updates the trainable parameters. The next batch uses these updated weights; epochs do not restart from scratch.'),
]:sub(title);p(body)

page('7. Conditioning and diffusion timestep')
sub('Two modality-specific tokens')
formula('e = ECGFounder(ecg)                   # [B,1024]\nl = LabEncoder(concat(labs, mask))    # [B,256]\nc_ecg = Linear1024to1024(e) + ID_ecg\nc_lab = Linear256to1024(l) + ID_lab\nc = stack(c_ecg, c_lab)               # [B,2,1024]')
p('Learned modality IDs distinguish the origin of each token. The lab feature remains a single embedding; we do not construct patches for individual lab values. The ECG embedding is pooled rather than a long sequence of temporal tokens in this implementation.')
sub('Time information')
p('SinusoidalPosEmb converts k into 128 sine/cosine values, using 64 frequencies and max_period=1000. The values provide a smooth representation of diffusion time. They describe corruption level; they are not ECG sample-position encodings.')
formula('time128 = concat(sin(k * frequencies), cos(k * frequencies))\ntime1024 = Linear4096to1024(Mish(Linear128to4096(time128)))\nencoded = Linear1024to1024(x_noisy).unsqueeze(1)\nquery = encoded + time1024.unsqueeze(1)')
p('The time embedding is added directly to the target token. This deliberately differs from the original generator\'s attention over six noisy gene groups. With a single target token, relying on attention over one key would not allow meaningful selection among positions.')
note('During training, changes in the diffusion loss can update ECGFounder and the lab encoder through c. During sampling, all parameters are fixed and c stays fixed for the whole reverse trajectory for that admission.')

page('8. Inside the 1024-wide denoiser')
p('The current query has shape [B,1,1024]. The condition contains ECG and lab tokens with shape [B,2,1024]. Three blocks repeatedly combine the query with those available-modality features.')
formula('For each of 3 blocks:\n  q_normalized = LayerNorm(query)\n  update = MultiHeadAttention(q_normalized, c, c)\n  query = TransformerEncoderLayer(query + update)\n\neps_hat = Linear1024to1024(LayerNorm(query + encoded)).squeeze(1)')
sub('Cross-attention')
formula('Attention(Q,K,V) = softmax(Q K^T / sqrt(d_head)) V\n8 heads; d_head = 1024 / 8 = 128\nAttention weights per head: [B,1,2]')
p('The query represents the current noisy CXR state. Keys and values come from ECG and labs. Each head can weight the two sources differently. Attention is not over the 14 diseases, and the 1024 feature coordinates are not treated as 1024 separate tokens.')
sub('Transformer and residuals')
p('Each PyTorch TransformerEncoderLayer uses eight-head self-attention, a 4096-wide feed-forward network, GELU, dropout 0.1 and pre-layer normalization. Since the query sequence has length one, self-attention cannot select between multiple CXR tokens; the feed-forward transformation and cross-modal conditioning are important here.')
p('Residual additions preserve the current query and the originally encoded noisy target rather than repeatedly replacing them. The final linear layer predicts unconstrained real-valued noise. A sigmoid or ReLU on eps_hat would be inappropriate because Gaussian noise has positive and negative values.')
sub('Why width changed')
p('The older output mapped a 256-wide representation to 1024 noise coordinates, restricting predictions to a low-dimensional affine subspace. Increasing width removes that specific restriction. It also increases the feed-forward width and parameter count; it does not prove the rest of the architecture is optimal.')

page('9. Training errors and their significance')
formula('r[i,j] = eps_hat[i,j] - eps[i,j]\nN = B * 1024\nL1  = sum(abs(r)) / N\nMSE = sum(r^2) / N\nL_noise = 0.5 * L1 + 0.5 * MSE')
p('PyTorch\'s default mean reduction averages both losses over the batch and all features. There is no second manual division by batch size. Loss values are not percentages and do not count the number of correctly reconstructed features.')
table(['Term','What it encourages','Important limitation'],[
 ('L1','Reduces typical absolute noise errors; each nonzero residual has a fixed-magnitude direct gradient contribution.','Does not by itself establish correct target reconstruction.'),
 ('MSE','Penalizes large noise errors more strongly; direct gradient grows with residual magnitude.','Averaging can hide difficult timesteps or channels.'),
 ('Equal mixture','Balances both objectives with the same scalar coefficients.','Equal coefficients do not guarantee equal gradient magnitudes or an optimal probabilistic estimator.'),
], [65,211,211])
p('For residual 3, the absolute error is 3 while squared error is 9. Their averaged contribution is 6 before averaging across coordinates. Under pure standard-Gaussian noise and a zero predictor, expected L1 is about 0.798 and expected MSE is 1; expected mixed loss is about 0.899.')
p('The current loss comes from the released PathGen implementation; its paper presents an MSE noise objective. Our code has no extra CXR reconstruction, cosine, contrastive, JSD, disease-classification or lab-autoencoder loss during diffusion training.')
note('L1/MSE are applied to <b>noise</b> during training. MAE/MSE reported after generation are applied to <b>raw CXR embeddings</b>. They are different quantities with different scales.')

page('10. How backpropagation reaches each encoder')
p('Autograd records differentiable operations during the forward pass. It does not explicitly compare ECG values with image pixels. The gradient tells the available-modality encoders how changing their features would improve noise prediction.')
formula('L_noise -> eps_hat -> output projection -> transformer blocks\n        -> cross-attention -> condition projections\n        -> ECGFounder parameters AND lab-encoder parameters\n\nNo gradient: real CXR cache, frozen JF encoder, sampled eps,\n             sampled timestep, normalization buffers')
sub('Direct loss derivative')
formula('For residual r != 0:\n  dL_noise / d eps_hat = (0.5 * sign(r) + r) / N\nAt r = 0, PyTorch uses a zero L1 subgradient.\n\ndL/d theta = (dL/d eps_hat) * (d eps_hat/d theta)\ndL/d phi   = (dL/d eps_hat) * (d eps_hat/d c) * (dc/d phi)')
p('These are schematic chain-rule products; the actual gradients are tensors and Jacobian-vector products. Attention softmax, linear layers, convolutions, normalization, activations and residual connections all provide differentiable paths. Training dropout masks affect that batch\'s forward and backward computations.')
sub('What gets updated?')
p('The entire pretrained ECGFounder backbone, lab MLP, modality IDs/projections, timestep MLP, noisy-target projection, attention/transformer parameters and output projection are trainable. Sinusoidal frequencies are deterministic. Feature mean/scale and beta/alpha schedules are buffers, not optimizer parameters.')
p('JF is not even in the Stage 1 training module: target preparation computed its frozen outputs beforehand. The classifier is also absent from the Stage 1 loss graph. No clinical prediction error flows backward through diffusion in either of our classifier experiments.')
note('A nonzero conditioning gradient proves that a learning path exists. It does not prove the model actually relies on patient-specific ECG/lab information. Shuffled-conditioning and constant-conditioning controls can test that dependence.')

page('11. Optimizer, accumulation and epochs')
p('Stage 1 uses Adam with two parameter groups. ECGFounder uses learning rate 0.00001; all other trainable diffusion/conditioning parameters use 0.0001. There is no learning-rate scheduler or explicit weight decay in this Stage 1 optimizer.')
formula('m <- beta1*m + (1-beta1)*gradient\nv <- beta2*v + (1-beta2)*(gradient^2)\nparameter <- parameter - lr * bias_corrected(m)\n                         / (sqrt(bias_corrected(v)) + epsilon)')
p('Adam keeps running first/second gradient moments for each trainable parameter. Learning rate controls update size; epsilon here is Adam\'s numerical stabilizer, not the sampled Gaussian noise eps. PyTorch default beta values are used.')
sub('The completed width-1024 run')
p('It used microbatch size 2 and accumulation 2, compared with microbatch 4 and accumulation 1 for the older run. The nominal effective batch size is 4 in both. Lightning handles loss scaling, backward calls, optimizer stepping and clearing gradients automatically. We do not divide by accumulation again inside p_losses.')
p('Two microbatch forward/backward passes occur before an ordinary update. The weights generally remain fixed between these accumulated backward passes. This is not perfectly identical to a physical batch of four because stochastic draws/dropout and some batch-sensitive operations or reductions can differ.')
sub('Epochs and continuation')
p('One epoch traverses all training admissions. The next epoch continues from existing weights and optimizer state. It does not reinitialize the encoders or denoiser. Seed 42 improves reproducibility but is not a general guarantee of bitwise equality across hardware, configurations or resumed data order.')
p('For exact training-state continuation use --resume with last.ckpt and keep the total epoch limit, for example 50. Merely loading model weights and restarting Adam is not equivalent to resuming its optimizer state. A changed hidden width needs a fresh run because parameter shapes differ.')

page('12. Validation and checkpoint selection')
p('Validation runs after each training epoch, with model.eval() and no weight updates. Dropout is disabled. For each validation batch, a local random generator is seeded with 100000 + batch_index, producing repeatable noise and timesteps for a fixed batching arrangement.')
p('The metric val_noise_loss averages the same L1/MSE objective on normalized real validation targets. It does not run a full reverse-diffusion chain. Changing validation batch size changes how fixed draws are assigned to admissions, so comparisons are not perfectly identical.')
table(['Setting','Implemented behaviour'],[
 ('Best checkpoint','Minimum validation noise loss; saves all trainable module states and normalization/schedule buffers'),
 ('last.ckpt','Latest resumable Lightning training state'),
 ('Patience 5','Stop after five consecutive validation checks without improvement'),
 ('Maximum epochs','50 by default; validation currently occurs once per epoch'),
 ('Generation quality','Measured separately by Evaluate_Diffusion.py; not the checkpoint monitor'),
], [116,371])
p('Training loss is measured with changing weights and active dropout; validation uses final epoch weights and no dropout. Therefore a slightly lower validation loss is not automatically suspicious. Persistent training improvement accompanied by worsening validation is a stronger overfitting signal.')
note('Our smooth, close training/validation curves showed successful optimization of the noise objective. They did not prove generation was accurate. The first generator failed badly despite smoothly decreasing loss.')
p('PathGen\'s released diffusion loop saves checkpoints at fixed intervals and does not call its validation function. Our automatic best-val-noise selection is an added design choice. The public code alone does not establish why a particular published checkpoint was selected.')

page('13. Reverse diffusion: generation from noise')
p('At inference, the model receives real ECG and labs but no real target CXR embedding. It creates condition tokens once, starts from a random [B,1024] Gaussian vector and calls the denoiser repeatedly. All parameters remain fixed.')
formula('x <- Normal(0, I)\nFor k = 999, 998, ..., 0:\n  eps_hat = denoiser(x, k, condition)\n  mean = (x - beta[k]*eps_hat/sqrt(1-alpha_bar[k]))\n         / sqrt(alpha[k])\n  posterior_var = beta[k]*(1-alpha_bar_previous[k])\n                  / (1-alpha_bar[k])\n  x <- mean + sqrt(posterior_var)*eta    if k > 0\n  x <- mean                              if k == 0\n  eta ~ Normal(0, I)\nFinally: z_generated = mu + scale*x')
p('alpha_bar_previous at code index 0 is defined as 1. Therefore the posterior variance there is zero. The final step returns the estimated mean without fresh random noise. A new Gaussian draw is used at each preceding stochastic step.')
p('The denoiser predicts noise; p_sample uses that prediction to calculate the next less-noisy vector. This separation is important: a model forward call is not by itself the entire reverse step. The schedule coefficients and posterior standard deviation also matter.')
sub('Why signed values are allowed')
p('Gaussian intermediate states and standardized clean targets can be negative. The implementation deliberately does not clamp them. Raw JF outputs are nonnegative because of a final backbone ReLU; large negative values after final denormalization indicate poor distribution matching, but clipping every intermediate state is not a principled fix.')
note('Training sees noisy <b>real targets</b>. Sampling sees the model\'s own earlier estimates. Errors can accumulate along that trajectory, and their effect can depend strongly on timestep. The complete chain must therefore be validated separately.')

page('14. Three samples and inference cost')
p('For a given admission, the ECG/lab condition is fixed but initial noise and intermediate stochastic draws vary. The evaluation code generates three independent trajectories, denormalizes their outputs and averages the resulting vectors.')
formula('z1 = sample(condition, independent random draws)\nz2 = sample(condition, independent random draws)\nz3 = sample(condition, independent random draws)\nz_average = (z1 + z2 + z3) / 3')
p('The classifier receives the averaged embedding once. This is not necessarily the same as averaging three classifier probabilities, because the classifier is nonlinear. Averaging may reduce Monte Carlo variation, but three draws do not guarantee improvement, and averaging can suppress genuine conditional variability.')
sub('sample_std in our report')
formula('For each admission and feature j:\n  sd[j] = std(z1[j], z2[j], z3[j], unbiased=False)\nsample_std = mean(sd over the 1024 features)')
p('This measures spread across generated vectors, in raw embedding units. It is not standard error of a clinical metric, feature reconstruction error, or calibrated uncertainty. Three samples provide a limited view of the output distribution. With one sample, this particular population-standard-deviation calculation becomes zero and provides no useful uncertainty estimate.')
sub('Why validation generation takes longer than one loss pass')
p('One training update samples one noise level per admission and performs one denoiser call per microbatch. Three generated embeddings require 3000 denoiser calls per batch, plus the available-modality encoding. Evaluate_Diffusion.py currently calls synthesize repeatedly, so ECG/lab encoding is also repeated per sample; this can be optimized without changing the mathematical target.')
p('The synthesis_test generator helper computes condition tokens once per batch and reuses them for all three samples. In both cases, no training occurs during generation.')

page('15. Comparing generated and real embeddings')
p('Evaluate_Diffusion.py loads saved normalization, schedules, encoders and the denoiser from one checkpoint. It synthesizes validation vectors from ECG/labs only. The cached real CXR vector is used afterward as a comparison target, never as an input to sampling.')
table(['Metric','Definition / direction'],[
 ('Cosine similarity','dot(g,r) / (||g||*||r||). Higher is better, up to 1. Measures direction; it can ignore magnitude mismatch.'),
 ('Spearman correlation','Correlation between ranks of the 1024 coordinates within the generated and real vector. Higher is better. Ties receive rank treatment from scipy.'),
 ('MAE','mean(abs(g-r)) in raw embedding units. Lower is better.'),
 ('MSE','mean((g-r)^2) in squared raw units. Lower is better and emphasizes large discrepancies.'),
 ('nMAE_train_std','mean(abs(g-r)/training_feature_scale). Lower is better. Scale has a 0.0001 floor.'),
 ('sample_std','Within-admission spread across generated samples, averaged over features. Spread alone does not establish accuracy.'),
], [109,378])
p('Metrics are computed for each admission; the summary averages each metric over 750 validation admissions. This is not the same as pooling all 750 x 1024 coordinates into one correlation. Constant-vector Spearman is undefined and represented as NaN.')
p('Cosine 0.184 is not 18.4% of the real CXR recovered. Neither correlation metric is a percentage of correct dimensions or clinical information. Feature values near zero can have small absolute errors without preserving patient-specific findings.')
note('Our nMAE_train_std is an explicitly chosen diagnostic, not an exact reproduction of the paper\'s gene-expression scaling. It should not be numerically compared directly with their nMAE. Raw MAE/MSE also depend on encoder and feature scale.')

page('16. Understanding the training-mean reference')
p('The training-mean reference takes the average raw real CXR vector across training admissions and predicts that same vector for every validation admission. It does not use validation ECG, labs, CXR inputs or clinical labels to choose its prediction.')
formula('reference_vector = mean(real_training_CXR_vectors, axis=admission)\nFor every validation admission:\n  reference_prediction = reference_vector')
p('JF embeddings share substantial structure across admissions. Many channels are sparse or have stable typical values. A constant vector can therefore obtain high within-vector cosine and Spearman against many patients, despite containing no individualized information.')
p('Our measured reference cosine 0.944 and Spearman 0.955 should be interpreted in this light. It is a strong numerical baseline for this representation, not evidence that a constant embedding diagnoses different patients.')
sub('What would constitute a useful improvement?')
p('A generator should approximate the feature distribution and demonstrate patient-specific information beyond the common mean. Relevant checks include reconstruction errors relative to the mean reference, matched-versus-shuffled pairing, finding prediction, and controls where ECG/lab conditioning is shuffled or held constant.')
sub('Why near-zero coordinates can look good')
p('After inverse standardization, a coordinate with tiny training scale remains small even if its standardized generated value is wrong. Consequently, an apparently close pair such as 0 versus 0.005 is not sufficient evidence that the model reconstructed meaningful information. Look at relative variation, all coordinates, and downstream behaviour.')
p('Do not select only visually close dimensions or a few favourable admissions. Reporting all-admission summaries and the distribution of per-admission errors avoids that selection bias. Spearman across feature channels also depends on the encoder\'s arbitrary coordinate representation, so it is not a direct biological correspondence metric.')

page('17. What the completed runs showed')
story.append(Image(str(ROOT/'docs/diffusion_guide_assets/noise_losses.png'),width=487,height=200))
table(['Metric','Width 256','Width 1024'],[
 ('Last logged validation noise loss','0.701217','0.167775'),
 ('Generation cosine','0.017018','0.183775'),
 ('Generation Spearman','0.017084','0.180061'),
 ('Raw MAE','15.295539','1.649729'),
 ('Raw MSE','813.873431','9.794385'),
 ('nMAE_train_std','81.004997','8.459774'),
 ('Across-sample spread','24.097086','2.545462'),
], [217,135,135])
p('The wider run clearly improved both noise prediction and generated-vector agreement. However, the microbatch/accumulation settings also changed, and feed-forward width increased from 1024 to 4096. This is evidence supporting the wider design, not a perfectly isolated width-only causal experiment.')
p('The current training-mean reference still has MAE 0.122729 and MSE 0.053672. Thus current diffusion remains substantially worse than that simple reference despite its large improvement over the first run.')
note('Observed facts: losses and reconstruction errors improved. Unproven hypotheses: which timesteps dominate the remaining errors, how much the generator uses conditioning, and how much CXR information ECG/labs cannot determine. Do not infer those causes from one loss curve alone.')

page('18. What finding prediction measures')
sub('Main experiment: train with real CXR features')
p('ECGFounder and the lab encoder are loaded from Stage 1 and frozen. Their 1024- and 256-value vectors are concatenated with the raw real CXR vector, giving 2304 features. A new 2304 -> 256 -> 14 MLP is trained. It uses GELU and dropout 0.1. Diffusion is stored in the checkpoint but is not called during classifier training.')
p('At proposed inference, a generated raw CXR vector replaces the real vector in the same trained classifier. The different generated-feature distribution can harm predictions. A separate baseline head receives only the original ECG/lab embeddings. The reference head receives real CXR features.')
table(['Recorded test condition','Macro AP','Macro AUROC'],[
 ('ECG + labs baseline','0.811151','0.615461'),
 ('ECG + labs + generated CXR','0.761474','0.522727'),
 ('ECG + labs + real CXR','0.886133','0.758792'),
], [270,108,109])
p('These recorded results cover 464 unique test admissions, 14 eligible AP findings and 11 eligible AUROC findings. They do not support benefit from generated features in that experiment. Future model selection should use validation rather than repeatedly choosing models based on this test outcome.')
sub('New synthesis_test experiment')
p('Freeze the generator, generate train/validation CXR vectors, and train a new 1024 -> 256 -> 14 classifier using only those generated vectors. This can adapt to their distribution. A good result would show predictive usefulness, not prove numerical recovery of the real CXR vector or equivalence to imaging.')

page('19. Classification loss and PathGen differences')
sub('Masked binary cross-entropy with logits')
formula('L_BCE = sum(mask * BCEWithLogits(logits, labels))\n        / max(1, sum(mask))\nmask = True for original labels 0 or 1\nmask = False for original labels -1 or NaN')
p('Unknown/uncertain labels are stored as zero placeholders but remain masked. An observed zero is a valid negative and contributes to the loss. Fourteen logits correspond to fourteen findings; sigmoid converts them to probabilities. Labels do not enter diffusion conditioning.')
p('AP measures precision-recall ranking performance; AUROC measures positive-versus-negative ranking. AP requires known positives and AUROC requires both classes. Macro values average the defined per-finding scores, not all patient-label entries. AP here is average precision, not necessarily trapezoidal PR-curve area.')
sub('What is retained from PathGen')
p('Conditional Gaussian diffusion, a sinusoidal time MLP, repeated cross-attention/transformer stages, an encoded-target residual, unconstrained noise prediction, the implemented equal L1/MSE mixture, and three-sample averaging. The public implementation generates six gene-expression groups from WSI patch embeddings; our target and conditioning modalities differ.')
sub('Deliberate changes')
p('One pooled CXR target replaces six gene groups. ECG/labs become conditioning tokens. Time is added directly. We use batch-first supported attention, registered schedule buffers, correct batched coefficient shapes and posterior standard deviation, and remove intermediate nonnegative clipping. We separate train/validation and add automatic checkpoint selection.')
p('The paper\'s main prose does not clearly specify real-only MCAT_GR training; that conclusion comes from its README training command and dataset-loader branches. Its released code loads real genes for ordinary MCAT_GR training and generated genes for specified evaluation branches. Our fusion head is simple concatenation, not a reproduction of MCAT_GR.')

page('20. Diagnostics before another full run')
for title,body in [
 ('Check error separately by timestep','An average loss can hide weak denoising near the end of sampling or in extremely noisy states. Use fixed validation admissions and draws when comparing models.'),
 ('Trace reverse-chain magnitudes','Record vector mean, standard deviation, norm and estimated clean-vector error at selected steps. This can reveal when outputs drift or expand.'),
 ('Check conditioning dependence','Shuffle ECG/lab pairing or replace condition tokens with fixed tokens during validation. If quality barely changes, the generator may be ignoring available-modality information.'),
 ('Check a small-subset fit','A small diagnostic can test whether the architecture and optimization can fit paired training targets at all. Do not mistake that fit for generalization.'),
 ('Preserve target and checkpoint identity','Verify checkpoint path/width, training normalization, JF weight hash, source preprocessing, admission order, sample count and dataset split.'),
 ('Use generated-path validation','For deployment performance, inspect the entire ECG/labs -> generated CXR -> prediction path on validation patients. Real-input classifier validation does not directly measure substitution quality.'),
]:sub(title);p(body)
note('Changes should answer a specific diagnosis. Better noise loss, higher cosine, a visually plausible decoded image, or a few close coordinates alone do not establish clinical equivalence. The current system generates representations and has no image decoder.')

page('21. Running and reading the experiments')
sub('Primary diffusion workflow')
formula('cd /home/rittick-dutta/Desktop/Research/pathgen\npython Prepare_CXR.py --batch_size 4\npython Stage1_Diffusion.py --width 1024 --batch_size 2 --accumulate 2 \\\n  --epochs 50 --patience 5 --output_dir runs/diffusion_width1024\npython Evaluate_Diffusion.py \\\n  --checkpoint runs/diffusion_width1024/version_0/checkpoints/best.ckpt \\\n  --output_dir runs/generation_validation_width1024 --samples 3')
p('Do not rerun target preparation if the cache already exists. Each new training invocation uses a new logging version. Use the printed checkpoint path. Changing model width requires fresh training; historical checkpoints still reconstruct their own saved width.')
sub('Notebooks')
table(['Notebook','Purpose'],[
 ('diffusion_training_history.ipynb','Epoch losses and train/validation gap; no generation required'),
 ('diffusion_results.ipynb','Saved full-generation similarity metrics'),
 ('compare_cxr_embeddings.ipynb','One admission\'s exact vectors, feature errors and distributions'),
 ('prediction_results.ipynb','Three-condition finding scores from saved test outputs'),
], [230,257])
sub('Synthesis-only classifier')
formula('cd /home/rittick-dutta/Desktop/Research/synthesis_test\npython prepare_embeddings.py --batch_size 4 --samples 3\npython train_classifier.py --batch_size 256 --epochs 50 --patience 5')
p('The preparation step may take hours because every training admission requires full sampling. The head then trains quickly on cached vectors. results.ipynb reads its validation tables. No real CXR embeddings are supplied to that classifier. Final test generation is a separate explicit evaluate.py command.')

page('22. Glossary and exact source map')
table(['Term','Meaning in this project'],[
 ('Embedding','A learned numerical representation, not a visible image'),
 ('Conditioning','Available ECG/lab information guiding the denoiser'),
 ('Denoiser','Trainable network that estimates added noise'),
 ('Diffusion wrapper','Schedule, corruption, loss and reverse-step computation around the network'),
 ('Gradient / backpropagation','Sensitivity of the objective to parameters, computed by the chain rule'),
 ('Checkpoint','Saved weights, buffers, architecture settings and training state'),
 ('Frozen','Parameters do not receive optimizer updates; evaluation mode also disables dropout'),
 ('Validation / test','Development assessment / final held-out assessment'),
 ('Baseline / reference','ECG-lab prediction head / real-CXR full-modality comparison'),
], [112,375])
sub('Implementation files, relative to Research/pathgen')
for name,role in [
 ('Prepare_CXR.py','Strict JF loading and target cache creation'),('Data/cxr_preprocessing.py; Data/ecg_preprocessing.py','Existing image/signal adapters'),('Data/datasets.py; Data/data_modules.py','Alignment, stage-aware loading and split checks'),('Models/denoiser.py; Models/conditioning.py','Time, tokens, attention, blocks and output'),('Models/diffusion.py','Forward equation, noise objective and reverse sampling'),('Modules/diffusion_lit.py; Stage1_Diffusion.py','Joint training, optimizer, validation and run setup'),('Utils/normalization.py; Utils/metrics.py','Training-fitted scales and evaluation definitions'),('Evaluate_Diffusion.py','Three-sample generation and real-vector comparison'),('Modules/prediction_lit.py; Evaluate.py','Frozen-feature classification and three-condition tests')]:
 story.append(Paragraph('<b>'+escape(name)+'</b><br/>'+escape(role),styles['SmallX']))

page('23. Sources and interpretation boundaries')
p('<b>Local source authority.</b> Equations and defaults in this guide were checked against the current local implementation on 27 November 2026. Run-specific settings and outcomes were read from existing saved files. A future code change can make this document stale.')
sub('Recorded output sources')
for name in ['runs/diffusion/version_0/metrics.csv','runs/diffusion_width1024/version_0/settings.json','runs/diffusion_width1024/version_0/metrics.csv','runs/generation_validation/validation_summary.csv','runs/generation_validation_width1024/validation_summary.csv','runs/final_test_width1024/test_summary.csv']:
 story.append(Paragraph(escape(name),styles['SmallX']))
sub('Research and upstream code')
p('PathGen: Dey et al., Generating crossmodal gene expression from cancer histopathology improves multimodal AI predictions, Nature Communications 17, 259. DOI: <link href="https://doi.org/10.1038/s41467-025-66961-9" color="#216783">10.1038/s41467-025-66961-9</link>. Reference code: <link href="https://github.com/Samiran-Dey/PathGen" color="#216783">github.com/Samiran-Dey/PathGen</link>. Local clone: Research/diffusion_model. Consult its license and our SOURCES.md before redistribution of derived code.')
p('The standard epsilon-prediction DDPM framework is described by Ho, Jain and Abbeel, Denoising Diffusion Probabilistic Models (2020). This document explains our implementation of that framework with PathGen-inspired conditioning; it is not an exact reproduction of the published experiment.')
p('Encoder sources: <link href="https://github.com/jfhealthcare/Chexpert" color="#216783">JF Healthcare/Chexpert</link> and <link href="https://github.com/PKUDigitalHealth/ECGFounder" color="#216783">PKUDigitalHealth/ECGFounder</link>. Existing source architectures and preprocessing adapters were reused; the lab encoder architecture comes from the project\'s PACX-style Stage 1 implementation.')
sub('What we can and cannot conclude')
p('We observed a large improvement after increasing width, but current generated embeddings still underperform the training-mean reference. The original fusion experiment did not benefit from synthesized features. The new synthesis-only classifier addresses a different question and must be assessed from its own saved validation and test results.')
p('A low training loss does not show anatomical recovery. A successful finding classifier does not establish exact embedding reconstruction. A generated representation cannot provide independent patient measurements absent from ECG/labs; it can exploit learned associations and CXR supervision to transform available information.')
note('The research claim remains empirical: does learning from real CXR representations improve prediction from ECG and labs on unseen patients? Answer it using correctly separated data, explicit comparison conditions and appropriately interpreted metrics.')

def footer(canvas,doc):
 canvas.saveState();w,h=A4
 canvas.setStrokeColor(colors.HexColor('#CFD9E3'));canvas.line(49,41,w-49,41)
 canvas.setFont('Body',8);canvas.setFillColor(colors.HexColor('#62768A'))
 canvas.drawString(49,28,'ECG + labs to CXR features | Implementation guide | 27 Nov 2026')
 canvas.drawRightString(w-49,28,str(doc.page));canvas.restoreState()
doc=SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=54,leftMargin=54,topMargin=48,bottomMargin=57,
 title='Conditional diffusion for ECG/labs-to-CXR embeddings: implementation guide',author='Research project documentation')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
