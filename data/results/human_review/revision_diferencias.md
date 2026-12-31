# Revisión de las diferencias (30 líneas)

Si no estás de acuerdo, cambia `diferencias` (YES, PARTIAL o NO) en `differences_review.csv`.

## r01 · PARTIAL

**Línea:** My research studies how autonomous vehicles can communicate their intentions to pedestrians with external light displays on the car body. What existing work is related to mine and how does my approach differ from it?

**Respuesta:**

[doc_2506.18605] focuses on gathering user-generated ideas for eHMI designs through a participatory, crowd-sourced approach, emphasizing multi-modal communication and the use of lights, symbols, and text. This work highlights the importance of involving users in the early stages of design to enhance intuitiveness and clarity. [doc_2507.08973] investigates the optimal placement of eHMI displays to maximize visibility for pedestrians, addressing the gap in knowledge regarding where these displays should be located on vehicles. [doc_2507.18836] explores how confidence cues can be communicated to pedestrians through external displays, showing that explicit uncertainty cues can influence pedestrian perceptions of safety and trust. [doc_2602.18798] presents an attention-guiding eHMI approach using projections to visualize risks and guide pedestrian attention, emphasizing the use of visual cues to enhance safety and clarity. Your research, which focuses on using external light displays to communicate intentions, aligns with these works but differs in its specific emphasis on light-based communication, potentially offering a more direct and intuitive method for conveying vehicle intentions to pedestrians.

**Nota:** solo una frase genérica al final

## r02 · YES

**Línea:** I am building a rule-based firewall that blocks known malware signatures in vehicle-to-cloud traffic of connected cars. Which papers are close to my work and what are the key differences?

**Respuesta:**

[doc_2507.14739] presents a hardware performance counter-based intrusion detection system (IDS) for detecting DoS attacks on automotive CAN bus networks. This paper focuses on using hardware counters to monitor deviations in application execution, which is different from your rule-based firewall approach that targets known malware signatures in vehicle-to-cloud traffic. The paper's emphasis is on real-time monitoring and anomaly detection through hardware metrics, whereas your work is more about signature-based filtering at the network level.

[doc_2512.08204] discusses rule-based detection methods for identifying malicious traffic in connected vehicles, including message rate violations and sequence freshness. This paper is closely related to your work as it also employs rule-based mechanisms for detecting cyber threats. However, it extends beyond signature-based detection by incorporating learning-based and hardware-based protection mechanisms, which are not part of your firewall's scope. Your firewall is focused on known malware signatures, while this paper explores a broader range of detection techniques.

[doc_2505.11551] provides an overview of learning-based IDSs for in-vehicle networks, which is more aligned with anomaly detection rather than rule-based signature filtering. While it discusses rule-based methods, it emphasizes machine learning and deep learning approaches, which differ from your firewall's signature-based approach. This paper is useful for understanding the broader context of IDSs but does not directly address your specific firewall design.

## r03 · YES

**Línea:** My work fuses LiDAR point clouds shared between several vehicles to see around occlusions. Which related papers exist and how is my research line different?

**Respuesta:**

[doc_2508.13007] "SlimComm: Doppler-Guided Sparse Queries for Bandwidth-Efficient Cooperative 3-D Perception" proposes a Doppler-guided semantic query generation method that selectively targets moving and occlusion-prone regions, achieving a superior accuracy-bandwidth trade-off. It also introduces a lightweight neighbour-selection scheme that transmits only a 3×3 halo of BEV features per query, significantly reducing transmitted bytes. Your work, which fuses LiDAR point clouds shared between several vehicles to see around occlusions, shares similarities in collaborative perception but differs in the use of Doppler radar for query generation and bandwidth efficiency. [doc_2508.07560] "Progressive Bird's Eye View Perception for Safety-Critical Autonomous Driving: A Comprehensive Survey" discusses V2V collaborative BEV perception, emphasizing the expansion of spatial perception and enhancement of BEV representations through real-time information exchange. Your research line differs by focusing on LiDAR point cloud fusion rather than a broader range of sensor data and collaborative frameworks. [doc_2505.03284] "OccCylindrical: Multi-Modal Fusion with Cylindrical Representation for 3D Semantic Occupancy Prediction" explores multi-modal fusion with cylindrical representation for 3D semantic occupancy prediction, which is different from your work as it involves a cylindrical coordinate system and multi-sensor fusion, whereas your work focuses on LiDAR point cloud fusion between vehicles.

## r04 · YES

**Línea:** I classify skin conditions from smartphone photographs with convolutional networks and treat the labels as exact. Which papers relate to my work and how do they differ from my approach?

**Respuesta:**

[doc_2602.17797] "Deep Learning for Dermatology: An Innovative Framework for Approaching Precise Skin Cancer Detection" relates to your work as it also employs convolutional neural networks for skin condition classification. However, this paper focuses on skin cancer detection using clinical and dermatoscopic images, whereas your work uses smartphone photographs. [doc_2508.11511] "Semi-Supervised Learning with Online Knowledge Distillation for Skin Lesion Classification" introduces a semi-supervised approach that reduces the need for extensive labeled data, which differs from your method that treats labels as exact. [doc_2603.25229] "An Image Dataset of Common Skin Diseases of Bangladesh and Benchmarking Performance with Machine Learning Models" provides a dataset for skin disease classification, which could be relevant to your work, but it focuses on a specific region and uses a different set of skin conditions.

## r05 · PARTIAL

**Línea:** I predict pedestrian trajectories in crowded train stations with a single model for all people, trained on a very large dataset. What existing work is related, and what differs from my line?

**Respuesta:**

[doc_2501.13848] presents a method using a Sparse Graph Convolutional Network (SGCN) to model pedestrian-to-pedestrian interactions and individual trajectory preferences, integrating scene features for improved prediction. This work is related as it also focuses on pedestrian trajectory prediction in crowded environments. However, your approach uses a single model for all people, whereas this paper employs a graph-based model that captures interactions between individuals. [doc_2609.10806] introduces TrajFusionNet+, a transformer-based model that fuses trajectory representations and scene graphs to predict pedestrian crossing intention, achieving state-of-the-art performance. This is relevant as it also addresses pedestrian behavior prediction in complex environments. However, your approach uses a single model for all pedestrians, while TrajFusionNet+ focuses on intention prediction and uses a more complex fusion mechanism. [doc_2603.01325] proposes spatially correlated discrete choice models for pedestrian movement prediction, emphasizing interpretability and behavioral modeling. This is related as it also aims to understand pedestrian behavior. However, your approach uses a single model for all people, while this paper focuses on discrete choice modeling and elasticity analysis. [doc_2508.04229] introduces an intention-enhanced diffusion model for multimodal pedestrian trajectory prediction, leveraging diffusion models for trajectory generation. This is relevant as it also addresses trajectory prediction in complex environments. However, your approach uses a single model for all people, while this paper focuses on multimodal prediction and diffusion-based generation. [doc_2602.05142] examines pedestrian behavior in autonomous vehicle encounters using naturalistic datasets, focusing on micro-level movement adjustments. This is related as it also studies pedestrian behavior in complex environments. However, your approach uses a single model for all people, while this paper focuses on naturalistic data and behavioral adjustments in specific scenarios.

**Nota:** repite la misma diferencia genérica

## r06 · YES

**Línea:** I work on predicting how small drug molecules bind to proteins using physics-based simulation only. Which papers in the collection are related and how do they differ from mine?

**Respuesta:**

[doc_2506.20043] "PocketVina Enables Scalable and Highly Accurate Physically Valid Docking through Multi-Pocket Conditioning" focuses on improving the accuracy and scalability of molecular docking using a physically valid approach with multi-pocket conditioning. This paper differs from your work in that it integrates advanced conditioning techniques to enhance the physical realism of docking simulations, which may not be part of your physics-based simulation approach. [doc_2604.16550] "An Interpretable Framework Applying Protein Words to Predict Protein-Small Molecule Complementary Pairing Rules" introduces an interpretable framework that uses protein words and small molecule fragments to predict binding rules, which is more rule-based and less simulation-driven compared to your physics-based simulations. [doc_2506.13196] "KEPLA: A Knowledge-Enhanced Deep Learning Framework for Accurate Protein-Ligand Binding Affinity Prediction" employs deep learning to predict binding affinities, which is a data-driven approach and differs from your physics-based simulation methods. [doc_2504.04654] "EquiCPI: SE(3)-Equivariant Geometric Deep Learning for Structure-Aware Prediction of Compound-Protein Interactions" uses geometric deep learning to predict compound-protein interactions, which is a machine learning approach and differs from your physics-based simulation methods.

## r07 · YES

**Línea:** I study backpropagation-trained convolutional networks for image classification on CIFAR-10. Are there papers that propose biologically inspired alternatives, and how do they differ from my approach?

**Respuesta:**

[doc_2501.17266] proposes a Hebbian Convolutional Neural Network (CNN) that uses local unsupervised learning mechanisms, such as hard Winner-Takes-All (WTA) competition, Gaussian lateral inhibition, and the Bienenstock–Cooper–Munro (BCM) learning rule, which are biologically plausible alternatives to backpropagation. This approach differs from your backpropagation-trained CNNs by relying on local learning rules rather than global credit assignment, which is central to backpropagation. [doc_2502.20411] introduces the Forward-Forward (FF) algorithm, a backpropagation-free method for training spiking neural networks (SNNs) that uses two forward passes to optimize each layer independently, without requiring backward passes or storing intermediate activations. This method is more biologically plausible due to its local learning nature and is suitable for low-power hardware, unlike your approach which relies on backpropagation. [doc_2509.20284] presents Bidirectional Spike-Based Distillation (BSD), a biologically inspired learning method that satisfies multiple biological plausibility criteria and achieves performance comparable to backpropagation in tasks like image generation and time-series forecasting. Unlike your approach, BSD does not use backpropagation but instead leverages spike-based distillation to train neural networks in a biologically plausible manner.

## r08 · YES

**Línea:** My research trains deep predictive coding networks with the precision matrix fixed to the identity to keep them simple. What related work exists and how does it differ from what I do?

**Respuesta:**

[doc_2605.20293] proposes a method that allows predictive coding networks to learn precision matrices dynamically, which is a key difference from your approach of fixing the precision matrix to the identity. This method uses hierarchical Gaussian filters to restore precision-weighted message passing, enabling dynamic uncertainty estimates and Hebbian-compatible update rules. [doc_2509.20269] combines Backpropagation and Predictive Coding for domain adaptation, leveraging the computational efficiency of Predictive Coding for continual learning, which is different from your focus on simplicity through fixed precision matrices. [doc_2603.06142] shows that predictive coding graphs are a superset of feedforward neural networks, suggesting that your approach, which fixes the precision matrix, is a simpler variant within this broader framework.

## r09 · NO

**Línea:** I make feed-forward networks robust to input noise by adding standard dropout layers. Which papers address the same problem differently?

**Respuesta:**

[doc_2507.19143] proposes "gradient dropout," which selectively nullifies hidden layer neuron gradients during backpropagation, while keeping forward passes active, as a method to enhance noise robustness. This approach is framed within compositional game theory and is combined with target variable noising using white noise or stable distributions. [doc_2604.08117] investigates the impact of internal noise in deep neural networks, focusing on the interplay between depth, neuron number, and noise injection step, and suggests that introducing noise during training can serve as an effective strategy for constructing robust neural networks. [doc_2512.04867] discusses the use of dropout as a regularization technique, interpreting it as ensemble learning, where each configuration of active neurons represents a separate model, and the final network is an averaging of an exponentially large number of sub-networks, contributing to fault tolerance.

**Nota:** lista artículos sin compararlos con el dropout

## r10 · YES

**Línea:** I study whether the number of authors of NLP papers predicts their citation count. Which related work exists and how does my research differ?

**Respuesta:**

[doc_2503.13485] discusses the quantification of research impact, including citation counts, and uses bibliometric data such as the Microsoft Academic Graph (MAG) to analyze the impact of AI-related papers. This paper focuses on the factors influencing citation counts but does not specifically examine the relationship between the number of authors and citation counts. [doc_2503.21114] explores pre-publication metrics, including the number of authors, and correlates them with post-publication metrics such as citation counts, which is directly relevant to your research. This paper investigates how the number of authors, along with other factors like gender and interdisciplinarity, influences the citation count of scientific papers. Your research differs by focusing specifically on NLP papers, whereas this paper includes a broader range of scientific disciplines. Additionally, your study may involve a more detailed analysis of the NLP field's specific dynamics, such as the impact of collaboration patterns in a rapidly evolving area like NLP.

## r11 · YES

**Línea:** I evaluate chatbots in multi-turn conversations only with paid human annotators. Which papers propose alternatives and how do they differ from my evaluation approach?

**Respuesta:**

<documents>
[doc_2510.05444] "SimulatorArena: Are User Simulators Reliable Proxies for Multi-Turn Evaluation of AI Assistants?" proposes using LLMs to simulate users for multi-turn evaluation, differing from your approach by relying on automated simulators rather than paid human annotators. This method is scalable and reduces costs associated with human evaluation. [doc_2604.17079] "Auditing Support Strategies in LLMs through Grounded Multi-Turn Social Simulation" employs a grounded multi-turn simulation framework to evaluate LLMs in support-seeking interactions, which also uses simulated agents rather than human annotators. This approach captures the dynamic and sequential nature of conversations, which is more aligned with real-world interactions than static human evaluations. [doc_2502.13012] "Towards a Design Guideline for RPA Evaluation: A Survey of Large Language Model-Based Role-Playing Agents" discusses various evaluation metrics for role-playing agents, but does not propose a specific alternative to human annotators. [doc_2608.23783] "Inter-dimension Dependence for Multi-Dimensional Evaluation of Open-Ended Text" focuses on evaluating open-ended text through multi-dimensional criteria, but again does not propose a substitute for human annotators. [doc_2509.11026] "Rethinking Human Preference Evaluation of LLM Rationales" emphasizes the importance of human annotations in evaluating LLM rationales, aligning closely with your approach and not offering an alternative.
</documents>

## r12 · PARTIAL

**Línea:** I am developing a new RAG metric that compares generated answers with reference answers using embeddings. Which existing work evaluates RAG metrics and how is my line different?

**Respuesta:**

[doc_2607.07302] evaluates several RAG metrics by comparing their scores with human evaluators and standard metrics like recall, highlighting the limitations and correlations of these metrics. This paper focuses on the empirical assessment of existing metrics in applied contexts. [doc_2511.01386] introduces RAGSmith, a framework for finding the optimal composition of retrieval-augmented generation methods across datasets, emphasizing the need for systematic evaluation of RAG components. [doc_2610.07731] discusses the use of reinforcement learning to align retrieval models with retrieval and downstream metrics, suggesting a novel approach to optimize retrieval quality. Your research line differs in that you are developing a new RAG metric that specifically compares generated answers with reference answers using embeddings, whereas existing work focuses on evaluating existing metrics or optimizing RAG pipelines through different methodologies.

**Nota:** una sola frase global

## r13 · YES

**Línea:** My research reduces social bias in text-only language models through data filtering before pre-training. Which papers are related and what are the key differences with my work?

**Respuesta:**

[doc_2602.15456] "In Agents We Trust, but Who Do Agents Trust? Latent Source Preferences Steer LLM Generations" discusses the role of biases in LLMs, including social biases, and how post-training methods can influence preference behaviors. This paper is related to your work as it also addresses social bias in LLMs, but it focuses on how different post-training methods can lead to different preference behaviors, whereas your work focuses on reducing social bias through data filtering before pre-training. 

[doc_2507.23067] "FairReason: Balancing Reasoning and Social Bias in MLLMs" explores mitigating social bias in multimodal large language models (MLLMs) through various strategies such as dataset reweighting and adversarial debiasing. This paper is related to your work as it also addresses social bias in language models, but it focuses on MLLMs and employs a combination of data and model-level strategies, whereas your work focuses on data filtering before pre-training in text-only models. 

[doc_2606.05936] "Epistemic Injustice in Language Models: An Audit of Pretraining Filters and Guardrails" examines the impact of pretraining filters and guardrails on marginalized social groups, highlighting the need to understand how these systems shape epistemic boundaries. This paper is directly related to your work as it investigates the effects of data filtering on social groups, which is a core aspect of your research. However, it focuses on auditing and understanding the consequences of filtering systems, whereas your work aims to reduce social bias through proactive data filtering before pre-training.

## r14 · YES

**Línea:** I train classical deep reinforcement learning agents with PPO to play Atari Pong. Are there papers that study quantum components in this setting, and how do they differ from my work?

**Respuesta:**

[doc_2603.10289] investigates how quantum entanglement enhances feature extraction in reinforcement learning tasks, showing that entangled quantum circuits outperform classical ones in playing Pong. This paper focuses on the empirical benefits of entanglement in quantum reinforcement learning (QRL), contrasting with classical methods like PPO. Unlike your classical PPO approach, this work explores quantum circuits with entanglement to improve representation quality, which is critical for downstream tasks. [doc_2609.16266] discusses quantum Q-learning, where parameterized quantum circuits are used to approximate the Q-function within a deep Q-learning framework. This approach differs from your classical PPO setup by incorporating quantum circuits to model the value function, aiming to leverage quantum properties for improved learning dynamics. [doc_2601.18953] explores reinforcement learning for quantum technology, including entanglement control in quantum systems, which is fundamentally different from classical PPO as it involves direct interaction with quantum environments and quantum states.

## r15 · YES

**Línea:** I work on safe reinforcement learning with constraint satisfaction in stationary environments. Which papers extend this idea, and how do they differ from my research line?

**Respuesta:**

[doc_2604.23576] introduces Safe Reinforcement Learning (Safe RL) that enforces safety constraints during training to ensure safe exploration in complex environments. This paper differs from your research line by focusing on nonlinear, continuous-control benchmarks and integrating control-theoretic methods to provide stronger safety guarantees. [doc_2607.07252] proposes a generalized framework for Safe RL using Model Predictive Control (MPC) to define a feasible state-action space and project actions onto this space during training and deployment. This approach differs by incorporating offline MPC computations and emphasizing real-world physical systems. [doc_2605.18842] extends Safe RL to nonstationary environments by introducing adaptive safety constraints that adjust based on context and predicted changes, differing from your stationary environment focus. [doc_2607.21646] introduces adjustment speed as a safety constraint for nonstationary RL, formalizing safety in terms of adaptation feasibility and proposing a proactive framework to anticipate unsafe adaptation regimes, which is distinct from your stationary environment research.

## r16 · YES

**Línea:** I protect semantic communication links in vehicles only with encryption of the transmitted features. Which papers study adversarial manipulation of those features and how is my approach different?

**Respuesta:**

[doc_2602.08801] "Verifying DNN-based Semantic Communication Against Generative Adversarial Noise" studies adversarial manipulation of semantic features by formulating adversarial noise generation as mixed integer programming and verifying end-to-end properties across multiple interconnected networks. This paper focuses on providing formal robustness guarantees against adversarial perturbations in semantic communication systems. Your approach, which relies solely on encryption of transmitted features, differs in that it does not incorporate formal verification frameworks or multi-network verification techniques, and instead focuses on securing the communication channel through encryption.

## r17 · YES

**Línea:** My cooperative driving system makes connected vehicles exchange raw camera frames with each other. Which related papers exist and what are the key differences with my work?

**Respuesta:**

[doc_2506.06474] "Edge-Enabled Collaborative Object Detection for Real-Time Multi-Vehicle Perception" discusses a framework called ECOD that leverages edge computing and multi-vehicle collaboration for real-time object detection. Unlike your system, which exchanges raw camera frames, ECOD uses aggregated object detection data and consensus-based voting to enhance perception, focusing on computational efficiency and reducing bandwidth usage. [doc_2610.11577] "CoCam4D: Geometry-Aware Cooperative 4D Perception for Camera-Only Autonomous Driving" presents a Bayesian framework for collaborative perception that models geometric uncertainty and uses compact Gaussian primitives for efficient communication, which differs from your approach of raw frame exchange. [doc_2505.00747] "Wireless Communication as an Information Sensor for Multi-agent Cooperative Perception: A Survey" highlights the challenges of transmitting raw data like camera frames due to bandwidth limitations and spatial redundancy, suggesting that your system may face similar constraints unless optimized for efficient transmission.

## r18 · PARTIAL

**Línea:** I control the steering of a self-driving car with a pure pursuit controller that always references the rear axle. Which work is related and how does my line differ?

**Respuesta:**

[doc_2507.12449] discusses the use of Pure Pursuit controllers for accurate path tracking in autonomous vehicles, emphasizing their stability and low computational demands. It also mentions the integration of perception modules for real-time responsiveness. [doc_2608.07740] reviews various lateral control methods, including Pure Pursuit, and highlights its limitations, such as tracking errors around tight corners and the challenge of tuning the lookahead distance. [doc_2507.12449] and [doc_2608.07740] both focus on Pure Pursuit but differ in their application and refinement. Your line, which references the rear axle, is similar to the Pure Pursuit method described in these papers, but your approach may differ in how you handle the lookahead distance and the integration of real-time data for dynamic adjustments.

**Nota:** diferencia vaga

## r19 · YES

**Línea:** I plan supply chain decisions with linear programming on historical averages. Which papers use learning-based methods for this and how do they differ from my approach?

**Respuesta:**

[doc_2608.10245] proposes a graph neural network (GNN)-guided genetic algorithm (GA) for supply chain optimization under cost uncertainty, which integrates learning-based methods with traditional optimization techniques. This paper differs from your approach by incorporating GNNs to guide the GA, allowing for more adaptive and data-driven decision-making, whereas your method relies on linear programming with historical averages. [doc_2511.00166] introduces a deep reinforcement learning (DRL) model for supply chain finance decision-making, which uses historical data to train a model that can make dynamic decisions. This approach differs from your method by using reinforcement learning to adaptively optimize decisions over time, rather than relying on static historical averages in linear programming. [doc_2606.22146] explores meta-reinforcement learning for multi-objective combinatorial supply chain optimization, which uses evolutionary algorithms to improve decision-making. This paper differs from your approach by employing a learning-based framework that evolves over time to optimize multiple objectives, whereas your method uses linear programming on historical averages. [doc_2609.01933] presents OR-Transformer, a deep reinforcement learning framework for real-time supply chain decision-making, which scales to large inventory sizes. This paper differs from your approach by using a transformer-based architecture to handle high-dimensional decision spaces, whereas your method uses linear programming on historical averages.

## r20 · YES

**Línea:** I compare deep forecasting models only on strongly seasonal benchmarks and report average error. What existing work questions this practice and how is my research different?

**Respuesta:**

[doc_2603.15506] questions the practice of evaluating deep forecasting models only on strongly seasonal benchmarks by arguing that such benchmarks may overemphasize the performance on patterns that simpler models can capture, leading to illusory gains. The paper advocates for a broader range of non-stationarities and less predictable dynamics in benchmarks to ensure that reported improvements reflect genuine methodological advances. Your research, which focuses on strongly seasonal benchmarks, differs by narrowing the evaluation scope, potentially overlooking the performance on more complex and varied time series dynamics.

## r21 · NO

**Línea:** I predict daily stock movements from historical prices alone with an LSTM. Which related papers exist and what do they do differently?

**Respuesta:**

[doc_2601.00197] presents an enhanced StockBot architecture that evaluates various time-series forecasting models, including attention-based and transformer-inspired models, but finds that a carefully constructed vanilla LSTM outperforms them in stock price forecasting, especially when trained with default hyperparameters. This paper highlights the robustness and data efficiency of recurrent models in financial forecasting. [doc_2507.19639] discusses the application of LSTM networks for stock price prediction, emphasizing their superiority over traditional time-series models like ARIMA and exploring hybrid approaches that combine LSTMs with other architectures such as CNNs and DBNs to improve prediction accuracy. [doc_2512.12250] focuses on using LSTM networks for volatility forecasting of the S&P 500 index, employing a hybrid approach that integrates stochastic volatility modeling with LSTM to enhance forecasting accuracy for long-term volatility trends.

**Nota:** resume artículos sin compararlos

## r22 · YES

**Línea:** I deploy spiking neural networks on a neuromorphic chip with weights trained offline and never updated. Which papers are close to my work and what are the key differences?

**Respuesta:**

[doc_2503.17394] discusses the challenge of temporal inflexibility in Spiking Neural Networks (SNNs), where models trained at a specific time step perform poorly when generalized to other time steps. This is relevant to your work as it addresses deployment constraints on neuromorphic chips, but your setup involves offline training and no updates, which differs from the focus on temporal flexibility and online adaptation.  
[doc_2505.05375] presents a framework for online test-time adaptation (OTTA) of SNNs, which is not directly applicable to your scenario since your model is not updated after deployment. However, the paper highlights the importance of neuromorphic compatibility and low-power adaptation, which aligns with your deployment environment.  
[doc_2604.16496] introduces a gradient-free continual learning method for SNNs, which is not relevant to your offline training and static weights setup. However, it emphasizes the importance of energy efficiency and compatibility with neuromorphic hardware, which is a shared concern.  
[doc_2603.11939] describes a neuromorphic chip with configurable acceleration for small-scale SNNs, which is closely related to your deployment environment. However, it focuses on hardware design rather than the training and deployment of SNNs, which is a key difference from your work.

## r23 · PARTIAL

**Línea:** My spiking neural network models contain only neurons and synapses. Are there papers that add other brain-inspired components, and how do they differ from my design?

**Respuesta:**

There are several papers that introduce brain-inspired components beyond just neurons and synapses in spiking neural networks (SNNs), which differ from your design in terms of additional elements such as memory, plasticity mechanisms, or temporal dynamics. For instance, [doc_2501.14490] introduces spatio-temporal dynamics and efficient computation by incorporating mechanisms that allow for parallelizable spiking neurons, which differ from your design by adding temporal and spatial processing capabilities. Similarly, [doc_2606.12287] integrates the self-attention mechanism from transformer models into SNNs, enabling more complex interactions between neurons and synapses, which is not present in your design. Lastly, [doc_2508.12846] proposes a custom ISA extension for RISC-V processors to support spiking neuron networks with Izhikevich neurons, which adds hardware-level support for specific neuron models, differing from your purely software-based approach.

**Nota:** genérica e inventa que es solo software

## r24 · YES

**Línea:** I recognise human actions from event cameras by accumulating events into low-rate frames and classifying the whole clip. Which work addresses this differently?

**Respuesta:**

[doc_2507.07734] introduces EEvAct, which uses high-rate two-stream spiking neural networks (SNNs) for early event-based action recognition, differing from your approach by processing events at a high rate without accumulating them into low-rate frames. [doc_2503.17132] presents TS-SNN, a temporal-guided SNN that employs temporal segment strategies for event-based human action recognition, which also avoids accumulating events into frames. [doc_2609.13328] proposes a convolutional spiking neural network with temporal augmentation for pedestrian crossing intent classification from event-based vision, which similarly processes events directly without frame accumulation. [doc_2611.03465] focuses on high frame rate HDR video reconstruction from a single LDR frame and events, which is different as it deals with video reconstruction rather than action recognition. [doc_2508.14856] introduces EventSSEG, an event-driven self-supervised segmentation method that leverages probabilistic attention, which again processes events directly without frame accumulation.

## r25 · PARTIAL

**Línea:** I detect sarcasm in tweets using a lexicon of sentiment words. Which related papers exist and how does my method differ from them?

**Respuesta:**

[doc_2510.10729] presents a modular deep learning framework using deep convolutional neural networks (DCNNs) combined with contextual embedding models to detect sarcasm in tweets by capturing local text patterns and contextual indicators such as irony and sentiment contradiction. [doc_2505.16258] introduces IRONIC, a coherence-aware reasoning chain approach for multi-modal sarcasm detection, which uses both general coherence rationales and task-specific instructions to handle inconsistencies in reasoning steps. [doc_2601.08302] focuses on enhancing sentiment classification and irony detection in large language models through advanced prompt engineering techniques, aiming to improve model performance by leveraging structured prompts. Your method, which uses a lexicon of sentiment words, differs by relying on pre-defined sentiment terms rather than deep learning models or reasoning chains, making it potentially simpler and faster but possibly less nuanced in capturing the complex context of sarcasm.

**Nota:** una sola frase global

## r26 · YES

**Línea:** I give a language model robot coordinates as plain decimal numbers in the prompt to guide manipulation. Which papers propose other representations and how is my line different?

**Respuesta:**

[doc_2602.15872] "MARVL: Multi-Stage Guidance for Robotic Manipulation via Vision-Language Models" proposes the use of vision-language models to guide robotic manipulation, leveraging multimodal inputs such as visual and textual information. This approach differs from your line, which uses plain decimal numbers for coordinates, as it integrates visual and linguistic data for more nuanced and context-aware guidance. [doc_2503.04280] "Towards Autonomous Reinforcement Learning for Real-World Robotic Manipulation with Large Language Models" explores the use of large language models to synthesize rewards and policies for robotic tasks, focusing on reinforcement learning frameworks. This differs from your approach, which directly provides coordinates in the prompt, as it emphasizes the integration of language models within reinforcement learning systems to guide manipulation. [doc_2504.09586] "Short-Path Prompting in LLMs: Analyzing Reasoning Instability and Solutions for Robust Performance" discusses methods to enhance reasoning performance through instruction-guided and rule-based filtering, which is distinct from your direct coordinate input method. Your line is more straightforward and less reliant on complex reasoning or multimodal inputs.

## r27 · YES

**Línea:** I align a chatbot with RLHF using immediate thumbs-up ratings from users. Which work studies problems of this setup and how does my approach compare?

**Respuesta:**

[doc_2501.08617] discusses the misalignment issues in standard RLHF setups, where immediate feedback leads to a decline in real utility over time, suggesting that such methods may not fully align with users' long-term goals. Your approach of using immediate thumbs-up ratings may face similar challenges, as it could prioritize short-term satisfaction over long-term utility. [doc_2603.20063] highlights the novelty of applying reinforcement learning to time-series prediction, emphasizing the removal of human operators and the use of RL for fine-tuning. While your setup involves human feedback, it differs in that it does not fully automate the feedback process, which could affect scalability and consistency. [doc_2503.13538] presents an alternative to RLHF by learning alignment from demonstration data rather than explicit human preferences, which could offer a more scalable and less subjective approach compared to your immediate thumbs-up ratings. Your method, while user-centric, may be more susceptible to biases and inconsistencies in user feedback.

## r28 · YES

**Línea:** I decide whether a model was distilled from another one by testing it right after supervised fine-tuning. Which papers are related and what are the differences with my work?

**Respuesta:**

[doc_2609.32749] "Retrospective Distillation Attribution via Normalized Response Similarity" proposes a method called SCOUT that identifies the distillation source by analyzing syntactic patterns in the model's outputs without requiring access to model weights or historical checkpoints. This is different from your work, which tests models right after supervised fine-tuning, as SCOUT supports auditing models that may undergo further training steps. [doc_2502.19557] "Distill Not Only Data but Also Rewards: Can Smaller Language Models Surpass Larger Ones?" focuses on improving student models through reinforcement learning by distilling both teacher responses and reward signals, which is a different approach compared to your method of testing post-SFT.

## r29 · PARTIAL

**Línea:** I generate GPU kernels by prompting a general-purpose language model without further training. Which papers are close to this and how do they differ from my approach?

**Respuesta:**

[doc_2602.11000] discusses the challenges of generating high-performance GPU kernels using large language models, highlighting the need for specialized training and data. This paper is close to your approach as it also involves prompting a general-purpose language model for kernel generation, but it emphasizes the limitations of supervised fine-tuning and the need for more tailored methods. Your approach does not involve further training, which is a key difference. [doc_2502.04357] focuses on using embeddings for reward modeling in large language models without GPUs, which is somewhat related as it involves using pre-trained models for specific tasks. However, it is more focused on reward modeling and alignment rather than kernel generation. Your approach is more about direct generation without additional training, which is a significant difference.

**Nota:** se contradice

## r30 · PARTIAL

**Línea:** I study continual reinforcement learning using the standard discounted return as the only objective. Which papers challenge this formulation and how is my research different?

**Respuesta:**

[doc_2506.21872] discusses the standard discounted return formulation in continual reinforcement learning (CRL) and highlights its importance in ensuring convergence of the infinite sum. However, it also points out that the formulation assumes an interaction loop without enforced termination, which may not always align with real-world scenarios where tasks are episodic. This paper challenges the assumption that the discounted return is universally applicable and suggests that alternative formulations, such as the average reward, might be more suitable in certain settings. Your research, which uses the standard discounted return as the only objective, differs from this paper by focusing on a more traditional and widely accepted formulation, which may be more suitable for tasks that do not involve continuous interaction without termination.

**Nota:** superficial
