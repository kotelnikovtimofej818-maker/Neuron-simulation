using System.Threading.Tasks;
using System;
using System.Runtime.InteropServices;


namespace NeuronsSim
{
    public class NeuronNet
    {
        //просто заглушки перед началом
        //списки нейронов
        public inputNeuron[] inputNeurons = [];
        public hiddenNeuron[] hiddenNeurons = [];
        public outputNeuron[] outputNeurons = [];
        public dopaminInputNeuron[] dopaminInputNeurons = [];
        public dopaminHiddenNeuron[] dopaminHiddenNeurons = [];
        public dopaminOutputNeuron[] dopaminOutputNeurons = [];
        //главная часть 
        
        public static float MaxDistance = 4f;//настройки пространства
        public float PoleX = 10f;
        public float PoleY = 0f;
        public float PoleZ = 10f;

        public abstract class BaseNeuron
        {
            public float X { get; set; }
            public float Y { get; set; }
            public float Z { get; set; }

            public double Value { get; set; }
        }
        public struct Synapse
        {
            public BaseNeuron Source; // Ссылка на нейрон, откуда идёт сигнал
            public double Weight;     // Вес этой связи

            public Synapse(BaseNeuron source, double weight)
            {
                Source = source;
                Weight = weight;
            }
        }
        
        
        //под главная часть
        
        //виды нейронов
        public class inputNeuron : BaseNeuron
        {
            public inputNeuron(float x, float y, float z) => (X, Y, Z) = (x, y ,z); 
            //public static inputNeuron operator +(inputNeuron a, inputNeuron b) => new inputNeuron(a.X+b.X, a.Y+b.Y, a.Z+b.Z);
        }
        public class hiddenNeuron : BaseNeuron
        {
            public int IDhid;
            public double delta;
            public double alpha { get; set; } = 0.01;
            public float energy = 1f;
            public List<Synapse> weight = new List<Synapse>();

            // Функция активации и её производная (по умолчанию стоят линейные, чтобы не было null)
            public Func<double, double> Activation = Activations.Linear;
            public Func<double, double> Derivative = Activations.LinearDeriv;

            public hiddenNeuron(float x, float y, float z, int idHid) 
                => (X, Y, Z, IDhid) = (x, y, z, idHid);
        }
        public class outputNeuron : BaseNeuron
        {
            public double delta;
            public double alpha { get; set; } = 0.01;
            public List<Synapse> weight = new List<Synapse>();
            public List<Synapse> dopaminWeight = new List<Synapse>(); // Связи от выходов критика
            public outputNeuron(float x, float y, float z) => (X, Y, Z) = (x, y, z);
        }
        // дофаминовые
        public class dopaminInputNeuron : BaseNeuron
        {
            public double alpha { get; set; } = 0.01;

            public dopaminInputNeuron(float x, float y, float z) => (X, Y, Z) = (x, y, z);
        }
        public class dopaminHiddenNeuron : BaseNeuron
        {
            public int IDhid;
            public double delta;
            public double alpha { get; set; } = 0.01;
            public List<Synapse> weight = new List<Synapse>();

            public Func<double, double> Activation = Activations.Linear;
            public Func<double, double> Derivative = Activations.LinearDeriv;

            public dopaminHiddenNeuron(float x, float y, float z, int idHid)
                => (X, Y, Z, IDhid) = (x, y, z, idHid);
        }
        public class dopaminOutputNeuron : BaseNeuron
        {
            public double delta;
            public double alpha { get; set; } = 0.01;
            public List<Synapse> weight = new List<Synapse>();       // Входы для предсказания (от input, hidden, output)
            public List<Synapse> rewardWeight = new List<Synapse>(); // Связи с истинной наградой (dopaminInputNeuron)
            public dopaminOutputNeuron(float x, float y, float z) => (X, Y, Z) = (x, y, z);
        }
        //===================================

        //функции активации и их производные
        public static class Activations
        {
            public static readonly Func<double, double> Sigmoid = x => 1.0 / (1.0 + Math.Exp(-x));
            public static readonly Func<double, double> SigmoidDeriv = y => y * (1.0 - y);

            public static readonly Func<double, double> Relu = x => x > 0 ? x : 0;
            public static readonly Func<double, double> ReluDeriv = y => y > 0 ? 1.0 : 0.0;

            public static readonly Func<double, double> Linear = x => x;
            public static readonly Func<double, double> LinearDeriv = _ => 1.0;
        }
        //==================================
    
        public NetOpertion Operations { get; }
        public NetTraning Training { get; }
        public NetGeneration Generation { get; }

        public NeuronNet()
        {
            Operations = new NetOpertion(this);
            Training = new NetTraning(this);
            Generation = new NetGeneration(this);
        }
        public class NetTraning
        {
            private readonly NeuronNet _agent;
            public NetTraning(NeuronNet agent) => _agent = agent;

            private static double Clip(double val)
            {
                if (double.IsNaN(val)) return 0.0;
                return Math.Clamp(val, -1.0, 1.0);
            }

            // 1. Обучение основной сети с учителем (Backpropagation)
            public void DeepLearn(ReadOnlySpan<double> inputs, ReadOnlySpan<double> target)
            {
                ReadOnlySpan<double> pred = _agent.Operations.Forward(inputs);

                var hiddens = _agent.hiddenNeurons;
                var outputs = _agent.outputNeurons;

                // Считаем ошибку выходного слоя и пробрасываем её на скрытые нейроны
                int outCount = Math.Min(pred.Length, target.Length);
                for (int i = 0; i < outCount; i++)
                {
                    var outNeuron = outputs[i];
                    double delta = Clip(pred[i] - target[i]);
                    outNeuron.delta = delta;

                    ReadOnlySpan<Synapse> synapses = CollectionsMarshal.AsSpan(outNeuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref readonly Synapse s = ref synapses[j];
                        if (s.Source is hiddenNeuron srcHidden)
                        {
                            srcHidden.delta += delta * s.Weight;
                        }
                    }
                }

                // Обратное распространение ошибки по скрытым слоям (с конца к началу)
                for (int i = hiddens.Length - 1; i >= 0; i--)
                {
                    var neuron = hiddens[i];
                    double derivative = neuron.Derivative(neuron.Value);
                    double delta = Clip(neuron.delta * derivative);
                    neuron.delta = delta;

                    if (delta == 0.0) continue;

                    ReadOnlySpan<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref readonly Synapse s = ref synapses[j];
                        if (s.Source is hiddenNeuron srcHidden)
                        {
                            srcHidden.delta += delta * s.Weight;
                        }
                    }
                }

                // Обновляем веса выходного слоя через ref Synapse (без копирования структур)
                for (int i = 0; i < outputs.Length; i++)
                {
                    var neuron = outputs[i];
                    double deltaAlpha = neuron.delta * neuron.alpha;
                    if (deltaAlpha == 0.0) continue;

                    Span<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref Synapse s = ref synapses[j];
                        s.Weight -= deltaAlpha * s.Source.Value;
                    }
                }

                // Обновляем веса скрытых слоёв
                for (int i = 0; i < hiddens.Length; i++)
                {
                    var neuron = hiddens[i];
                    double deltaAlpha = neuron.delta * neuron.alpha;
                    if (deltaAlpha == 0.0) continue;

                    Span<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref Synapse s = ref synapses[j];
                        s.Weight -= deltaAlpha * s.Source.Value;
                    }
                }

                _agent.Operations.Clearance();
            }

            // 2. Обучение критика (дофаминовой подсети) по истинной награде
            public void DopaminDeepLearn(ReadOnlySpan<double> inputs, ReadOnlySpan<double> actualRewards)
            {
                var dopInputs = _agent.dopaminInputNeurons;
                int rewCount = Math.Min(actualRewards.Length, dopInputs.Length);
                for (int i = 0; i < rewCount; i++)
                {
                    dopInputs[i].Value = actualRewards[i];
                }

                _agent.Operations.DopaminForward(inputs);

                var dopHiddens = _agent.dopaminHiddenNeurons;
                var dopOutputs = _agent.dopaminOutputNeurons;

                // Считаем ошибку предсказания награды на выходах критика
                for (int i = 0; i < dopOutputs.Length; i++)
                {
                    var outNeuron = dopOutputs[i];
                    double errorSum = 0.0;

                    ReadOnlySpan<Synapse> rewSynapses = CollectionsMarshal.AsSpan(outNeuron.rewardWeight);
                    for (int j = 0; j < rewSynapses.Length; j++)
                    {
                        ref readonly Synapse rs = ref rewSynapses[j];
                        errorSum += outNeuron.Value - (rs.Source.Value * rs.Weight);
                    }

                    double delta = Clip(errorSum);
                    outNeuron.delta = delta;

                    ReadOnlySpan<Synapse> synapses = CollectionsMarshal.AsSpan(outNeuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref readonly Synapse s = ref synapses[j];
                        if (s.Source is dopaminHiddenNeuron srcDopHid)
                        {
                            srcDopHid.delta += delta * s.Weight;
                        }
                    }
                }

                // Обратное распространение по скрытым слоям критика
                for (int i = dopHiddens.Length - 1; i >= 0; i--)
                {
                    var neuron = dopHiddens[i];
                    double derivative = neuron.Derivative(neuron.Value);
                    double delta = Clip(neuron.delta * derivative);
                    neuron.delta = delta;

                    if (delta == 0.0) continue;

                    ReadOnlySpan<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref readonly Synapse s = ref synapses[j];
                        if (s.Source is dopaminHiddenNeuron srcDopHid)
                        {
                            srcDopHid.delta += delta * s.Weight;
                        }
                    }
                }

                // Обновляем веса выходов критика
                for (int i = 0; i < dopOutputs.Length; i++)
                {
                    var neuron = dopOutputs[i];
                    double deltaAlpha = neuron.delta * neuron.alpha;
                    if (deltaAlpha == 0.0) continue;

                    Span<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref Synapse s = ref synapses[j];
                        s.Weight -= deltaAlpha * s.Source.Value;
                    }
                }

                // Обновляем веса скрытых слоёв критика
                for (int i = 0; i < dopHiddens.Length; i++)
                {
                    var neuron = dopHiddens[i];
                    double deltaAlpha = neuron.delta * neuron.alpha;
                    if (deltaAlpha == 0.0) continue;

                    Span<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref Synapse s = ref synapses[j];
                        s.Weight -= deltaAlpha * s.Source.Value;
                    }
                }

                _agent.Operations.Clearance();
            }

            // 3. Обучение с подкреплением (Actor-Critic / Dopamin RL)
            public void DopaminRL(ReadOnlySpan<double> inputs, double alpha = 0.01)
            {
                // 1. Прямой проход: Актор выбирает действие, Критик оценивает ситуацию
                ReadOnlySpan<double> pred = _agent.Operations.Forward(inputs);
                _agent.Operations.DopaminForward(inputs);

                var hiddens = _agent.hiddenNeurons;
                var outputs = _agent.outputNeurons;

                // 2. Считаем дофаминовый сигнал на выходах и пробрасываем его на скрытые слои
                for (int i = 0; i < outputs.Length; i++)
                {
                    var outNeuron = outputs[i];
                    double totalDopaminSignal = 0.0;

                    ReadOnlySpan<Synapse> dopSynapses = CollectionsMarshal.AsSpan(outNeuron.dopaminWeight);
                    for (int j = 0; j < dopSynapses.Length; j++)
                    {
                        ref readonly Synapse ds = ref dopSynapses[j];
                        totalDopaminSignal += ds.Source.Value * ds.Weight;
                    }

                    double act = Activations.Sigmoid(pred[i]);
                    double delta = Clip(totalDopaminSignal * (act * (1.0 - act)));
                    outNeuron.delta = delta;

                    ReadOnlySpan<Synapse> synapses = CollectionsMarshal.AsSpan(outNeuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref readonly Synapse s = ref synapses[j];
                        if (s.Source is hiddenNeuron srcHidden)
                        {
                            srcHidden.delta += delta * s.Weight;
                        }
                    }
                }

                // 3. Обратное распространение сигнала по скрытым слоям (от последнего слоя к первому)
                for (int i = hiddens.Length - 1; i >= 0; i--)
                {
                    var neuron = hiddens[i];
                    double derivative = neuron.Derivative(neuron.Value);
                    double delta = Clip(neuron.delta * derivative);
                    neuron.delta = delta;

                    if (delta == 0.0) continue;

                    ReadOnlySpan<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref readonly Synapse s = ref synapses[j];
                        if (s.Source is hiddenNeuron srcHidden)
                        {
                            srcHidden.delta += delta * s.Weight;
                        }
                    }
                }

                // 4. Обновляем веса выходов (+= для усиления действий с положительной наградой)
                for (int i = 0; i < outputs.Length; i++)
                {
                    var neuron = outputs[i];
                    double deltaAlpha = neuron.delta * alpha;
                    if (deltaAlpha == 0.0) continue;

                    Span<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref Synapse s = ref synapses[j];
                        s.Weight += deltaAlpha * s.Source.Value;
                    }
                }

                // 5. Обновляем веса скрытых слоёв
                for (int i = 0; i < hiddens.Length; i++)
                {
                    var neuron = hiddens[i];
                    double deltaAlpha = neuron.delta * alpha;
                    if (deltaAlpha == 0.0) continue;

                    Span<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref Synapse s = ref synapses[j];
                        s.Weight += deltaAlpha * s.Source.Value;
                    }
                }

                _agent.Operations.Clearance();
            }

        }
        public class NetOpertion
        {
            private readonly NeuronNet _agent;
            public NetOpertion(NeuronNet agent) => _agent = agent;

            private static bool IsInRange(BaseNeuron a, BaseNeuron b, float maxDistSq)
            {
                float dx = a.X - b.X;
                float dy = a.Y - b.Y;
                float dz = a.Z - b.Z;
                return (dx * dx + dy * dy + dz * dz) <= maxDistSq;
            }
            public void SeekConnections()
            {
                float maxDistSq = MaxDistance * MaxDistance;

                var inputs = _agent.inputNeurons;
                var hiddens = _agent.hiddenNeurons;
                var outputs = _agent.outputNeurons;

                var dopInputs = _agent.dopaminInputNeurons;
                var dopHiddens = _agent.dopaminHiddenNeurons;
                var dopOutputs = _agent.dopaminOutputNeurons;

                // 1. Скрытые нейроны основной сети
                Parallel.For(0, hiddens.Length, i =>
                {
                    var rnd = Random.Shared;
                    var current = hiddens[i];
                    current.weight.Clear();

                    for (int j = 0; j < inputs.Length; j++)
                        if (IsInRange(current, inputs[j], maxDistSq))
                            current.weight.Add(new Synapse(inputs[j], rnd.NextDouble() * 2.0 - 1.0));

                    for (int j = 0; j < i; j++)
                    {
                        var prev = hiddens[j];
                        if (prev.IDhid < current.IDhid && IsInRange(current, prev, maxDistSq))
                            current.weight.Add(new Synapse(prev, rnd.NextDouble() * 2.0 - 1.0));
                    }
                });

                // 2. Выходные нейроны основной сети (основные связи + связи от выходов критика)
                Parallel.For(0, outputs.Length, i =>
                {
                    var rnd = Random.Shared;
                    var current = outputs[i];
                    current.weight.Clear();
                    current.dopaminWeight.Clear();

                    for (int j = 0; j < inputs.Length; j++)
                        if (IsInRange(current, inputs[j], maxDistSq))
                            current.weight.Add(new Synapse(inputs[j], rnd.NextDouble() * 2.0 - 1.0));

                    for (int j = 0; j < hiddens.Length; j++)
                        if (IsInRange(current, hiddens[j], maxDistSq))
                            current.weight.Add(new Synapse(hiddens[j], rnd.NextDouble() * 2.0 - 1.0));

                    for (int j = 0; j < dopOutputs.Length; j++)
                        if (IsInRange(current, dopOutputs[j], maxDistSq))
                            current.dopaminWeight.Add(new Synapse(dopOutputs[j], rnd.NextDouble() * 2.0 - 1.0));
                });

                // 3. Скрытые нейроны дофаминовой сети (критика)
                Parallel.For(0, dopHiddens.Length, i =>
                {
                    var rnd = Random.Shared;
                    var current = dopHiddens[i];
                    current.weight.Clear();

                    for (int j = 0; j < inputs.Length; j++)
                        if (IsInRange(current, inputs[j], maxDistSq))
                            current.weight.Add(new Synapse(inputs[j], rnd.NextDouble() * 2.0 - 1.0));

                    for (int j = 0; j < outputs.Length; j++)
                        if (IsInRange(current, outputs[j], maxDistSq))
                            current.weight.Add(new Synapse(outputs[j], rnd.NextDouble() * 2.0 - 1.0));

                    for (int j = 0; j < i; j++)
                    {
                        var prev = dopHiddens[j];
                        if (prev.IDhid < current.IDhid && IsInRange(current, prev, maxDistSq))
                            current.weight.Add(new Synapse(prev, rnd.NextDouble() * 2.0 - 1.0));
                    }
                });

                // 4. Выходные нейроны дофаминовой сети (предсказание + привязка к истинной награде)
                Parallel.For(0, dopOutputs.Length, i =>
                {
                    var rnd = Random.Shared;
                    var current = dopOutputs[i];
                    current.weight.Clear();
                    current.rewardWeight.Clear();

                    for (int j = 0; j < inputs.Length; j++)
                        if (IsInRange(current, inputs[j], maxDistSq))
                            current.weight.Add(new Synapse(inputs[j], rnd.NextDouble() * 2.0 - 1.0));

                    for (int j = 0; j < dopHiddens.Length; j++)
                        if (IsInRange(current, dopHiddens[j], maxDistSq))
                            current.weight.Add(new Synapse(dopHiddens[j], rnd.NextDouble() * 2.0 - 1.0));

                    // Привязываем сенсоры истинной награды в отдельный список rewardWeight
                    for (int j = 0; j < dopInputs.Length; j++)
                        if (IsInRange(current, dopInputs[j], maxDistSq))
                            current.rewardWeight.Add(new Synapse(dopInputs[j], rnd.NextDouble() * 2.0 - 1.0));
                });
            }
            private double[] _outputBuffer = Array.Empty<double>();
            public ReadOnlySpan<double> Forward(ReadOnlySpan<double> inputs)
            {
                var inNeurons = _agent.inputNeurons;
                var hidNeurons = _agent.hiddenNeurons;
                var outNeurons = _agent.outputNeurons;

                // 1. Записываем входные сигналы
                int count = Math.Min(inputs.Length, inNeurons.Length);
                for (int i = 0; i < count; i++)
                {
                    inNeurons[i].Value = inputs[i];
                }

                // 2. Прямой проход по скрытым нейронам (идут строго по слоям 0, 1, 2...)
                for (int i = 0; i < hidNeurons.Length; i++)
                {
                    
                    var neuron = hidNeurons[i];
                    double sum = 0;
                    neuron.energy = 0; // <-- Сбрасываем энергию перед проходом

                    // Превращаем List<Synapse> в Span для сверхбыстрого чтения без копирования
                    ReadOnlySpan<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref readonly Synapse s = ref synapses[j];
                        sum += s.Source.Value * s.Weight;
                    }

                    // Вызываем функцию
                    neuron.Value = neuron.Activation(sum);
                }

                // 3. Прямой проход по выходным нейронам
                if (_outputBuffer.Length != outNeurons.Length)
                    _outputBuffer = new double[outNeurons.Length];

                for (int i = 0; i < outNeurons.Length; i++)
                {
                    var neuron = outNeurons[i];
                    double sum = 0;

                    ReadOnlySpan<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref readonly Synapse s = ref synapses[j];
                        sum += s.Source.Value * s.Weight;
                    }

                    neuron.Value = sum;
                    _outputBuffer[i] = sum;
                }

                // надо для оптимизации 
                // 4. Волна энергии от выходов к скрытым нейронам
                for (int i = 0; i < outNeurons.Length; i++)
                {
                    ReadOnlySpan<Synapse> synapses = CollectionsMarshal.AsSpan(outNeurons[i].weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        if (synapses[j].Source is hiddenNeuron srcHidden)
                        {
                            srcHidden.energy += 1f;
                        }
                    }
                }

                // 5. Волна энергии назад по скрытым слоям (идём с конца массива к началу!)
                for (int i = hidNeurons.Length - 1; i >= 0; i--)
                {
                    var neuron = hidNeurons[i];
                    if (neuron.energy <= 0) continue; // Если в этот нейрон энергия не пришла, дальше передавать нечего!

                    ReadOnlySpan<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        if (synapses[j].Source is hiddenNeuron srcHidden)
                        {
                            srcHidden.energy += neuron.energy;
                        }
                    }
                }

                return _outputBuffer;
            }
            
            private double[] _dopaminOutputBuffer = Array.Empty<double>();
            public ReadOnlySpan<double> DopaminForward(ReadOnlySpan<double> inputs)
            {
                var inNeurons = _agent.inputNeurons;
                var dopHidNeurons = _agent.dopaminHiddenNeurons;
                var dopOutNeurons = _agent.dopaminOutputNeurons;

                // 1. Записываем входные сигналы среды
                int count = Math.Min(inputs.Length, inNeurons.Length);
                for (int i = 0; i < count; i++)
                {
                    inNeurons[i].Value = inputs[i];
                }

                // 2. Прямой проход по скрытым нейронам критика (учитывают input, output и предыдущие скрытые критика)
                for (int i = 0; i < dopHidNeurons.Length; i++)
                {
                    var neuron = dopHidNeurons[i];
                    double sum = 0;

                    ReadOnlySpan<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref readonly Synapse s = ref synapses[j];
                        sum += s.Source.Value * s.Weight;
                    }

                    neuron.Value = neuron.Activation(sum);
                }

                // 3. Прямой проход по выходным нейронам критика (предсказание ожидаемой награды)
                if (_dopaminOutputBuffer.Length != dopOutNeurons.Length)
                    _dopaminOutputBuffer = new double[dopOutNeurons.Length];

                for (int i = 0; i < dopOutNeurons.Length; i++)
                {
                    var neuron = dopOutNeurons[i];
                    double sum = 0;

                    ReadOnlySpan<Synapse> synapses = CollectionsMarshal.AsSpan(neuron.weight);
                    for (int j = 0; j < synapses.Length; j++)
                    {
                        ref readonly Synapse s = ref synapses[j];
                        sum += s.Source.Value * s.Weight;
                    }

                    neuron.Value = sum;
                    _dopaminOutputBuffer[i] = sum;
                }

                return _dopaminOutputBuffer;
            }
           
            public void Clearance()
            {
                // Основная сеть
                var inNeurons = _agent.inputNeurons;
                for (int i = 0; i < inNeurons.Length; i++)
                    inNeurons[i].Value = 0;

                var hidNeurons = _agent.hiddenNeurons;
                for (int i = 0; i < hidNeurons.Length; i++)
                {
                    hidNeurons[i].Value = 0;
                    hidNeurons[i].delta = 0;
                }

                var outNeurons = _agent.outputNeurons;
                for (int i = 0; i < outNeurons.Length; i++)
                {
                    outNeurons[i].Value = 0;
                    outNeurons[i].delta = 0;
                }

                // Дофаминовая сеть (Критик)
                var dopInNeurons = _agent.dopaminInputNeurons;
                for (int i = 0; i < dopInNeurons.Length; i++)
                    dopInNeurons[i].Value = 0;

                var dopHidNeurons = _agent.dopaminHiddenNeurons;
                for (int i = 0; i < dopHidNeurons.Length; i++)
                {
                    dopHidNeurons[i].Value = 0;
                    dopHidNeurons[i].delta = 0;
                }

                var dopOutNeurons = _agent.dopaminOutputNeurons;
                for (int i = 0; i < dopOutNeurons.Length; i++)
                {
                    dopOutNeurons[i].Value = 0;
                    dopOutNeurons[i].delta = 0;
                }
            }
            public void Optimization()
            {
                var hiddens = _agent.hiddenNeurons;
                if (hiddens.Length == 0) return;

                // 1. Прогоняем тестовый сигнал, чтобы раздать energy (используем stackalloc без кучи!)
                int inCount = _agent.inputNeurons.Length;
                Span<double> testInputs = inCount <= 128 ? stackalloc double[inCount] : new double[inCount];
                testInputs.Fill(1.0);
                Forward(testInputs);

                // 2. Считаем, сколько нейронов выжило
                int aliveCount = 0;
                for (int i = 0; i < hiddens.Length; i++)
                {
                    if (hiddens[i].energy >= 1f)
                        aliveCount++;
                }

                // Если все нейроны живы — ничего пересоздавать не нужно!
                if (aliveCount == hiddens.Length)
                {
                    Clearance();
                    return;
                }

                // 3. Собираем выжившие нейроны в новый плоский массив точного размера
                var optimizedHiddens = new hiddenNeuron[aliveCount];
                int writeIdx = 0;
                for (int i = 0; i < hiddens.Length; i++)
                {
                    if (hiddens[i].energy >= 1f)
                    {
                        optimizedHiddens[writeIdx++] = hiddens[i];
                    }
                }

                _agent.hiddenNeurons = optimizedHiddens;

                // 4. Очищаем висячие ссылки на удалённые нейроны из синапсов оставшихся нейронов
                PruneDeadSynapses();
                Clearance();
            }
            private void PruneDeadSynapses()
            {
                for (int i = 0; i < _agent.hiddenNeurons.Length; i++)
                {
                    var weights = _agent.hiddenNeurons[i].weight;
                    for (int j = weights.Count - 1; j >= 0; j--)
                    {
                        if (weights[j].Source is hiddenNeuron h && h.energy < 1f)
                        {
                            weights.RemoveAt(j);
                        }
                    }
                }

                for (int i = 0; i < _agent.outputNeurons.Length; i++)
                {
                    var weights = _agent.outputNeurons[i].weight;
                    for (int j = weights.Count - 1; j >= 0; j--)
                    {
                        if (weights[j].Source is hiddenNeuron h && h.energy < 1f)
                        {
                            weights.RemoveAt(j);
                        }
                    }
                }
            }

        }
        public class NetGeneration
        {
            private readonly NeuronNet _agent;
            public NetGeneration(NeuronNet agent) => _agent = agent;

            // Равномерное случайное смещение внутри сферы радиусом maxRadius
            private static (float dx, float dy, float dz) GetRandomSphereOffset(float maxRadius)
            {
                var rnd = Random.Shared;
                double theta = rnd.NextDouble() * 2.0 * Math.PI;
                double zNorm = rnd.NextDouble() * 2.0 - 1.0;
                double rXY = Math.Sqrt(1.0 - zNorm * zNorm);

                float r = maxRadius * (float)Math.Cbrt(rnd.NextDouble());

                return (
                    (float)(rXY * Math.Cos(theta) * r),
                    (float)(zNorm * r),
                    (float)(rXY * Math.Sin(theta) * r)
                );
            }

            public void FullGeneration(int countIn, int[] layersHid, int countOut)
            {
                _agent.inputNeurons = GenerateInputs(countIn);
                _agent.hiddenNeurons = GenerateHiddens(layersHid);
                _agent.outputNeurons = GenerateOutputs(countOut);
            }

            public inputNeuron[] GenerateInputs(int countIn)
            {
                if (countIn <= 0) return [];

                var rnd = Random.Shared;
                var result = new inputNeuron[countIn]; // Выделяем точный массив 1 раз

                float startX = (float)rnd.NextDouble() * _agent.PoleX - _agent.PoleX * 0.5f;
                float startY = (float)rnd.NextDouble() * _agent.PoleY - _agent.PoleY * 0.5f;
                float startZ = (float)rnd.NextDouble() * _agent.PoleZ - _agent.PoleZ * 0.5f;

                result[0] = new inputNeuron(startX, startY, startZ);

                for (int i = 1; i < countIn; i++)
                {
                    var (dx, dy, dz) = GetRandomSphereOffset(MaxDistance);
                    var prev = result[i - 1];
                    result[i] = new inputNeuron(prev.X + dx, prev.Y + dy, prev.Z + dz);
                }

                return result;
            }

            public hiddenNeuron[] GenerateHiddens(int[] layersHid)
            {
                if (layersHid == null || layersHid.Length == 0) return [];

                // Считаем точное общее количество скрытых нейронов заранее -> 0 перевыделений памяти!
                int totalHidden = 0;
                for (int i = 0; i < layersHid.Length; i++)
                    totalHidden += layersHid[i];

                if (totalHidden <= 0) return [];

                var rnd = Random.Shared;
                var result = new hiddenNeuron[totalHidden];
                int writeIndex = 0;
                int prevLayerStart = 0;

                for (int layerIdx = 0; layerIdx < layersHid.Length; layerIdx++)
                {
                    int layerCount = layersHid[layerIdx];
                    int currentLayerStart = writeIndex;

                    for (int j = 0; j < layerCount; j++)
                    {
                        // Выбираем родительский нейрон для привязки координат
                        BaseNeuron parent = layerIdx == 0
                            ? _agent.inputNeurons[rnd.Next(_agent.inputNeurons.Length)]
                            : result[prevLayerStart + rnd.Next(layersHid[layerIdx - 1])];

                        var (dx, dy, dz) = GetRandomSphereOffset(MaxDistance);
                        var neuron = new hiddenNeuron(parent.X + dx, parent.Y + dy, parent.Z + dz, layerIdx);

                        // Назначаем случайную функцию активации без аллокаций
                        if (rnd.Next(2) == 0)
                        {
                            neuron.Activation = Activations.Sigmoid;
                            neuron.Derivative = Activations.SigmoidDeriv;
                        }
                        else
                        {
                            neuron.Activation = Activations.Relu;
                            neuron.Derivative = Activations.ReluDeriv;
                        }

                        result[writeIndex++] = neuron;
                    }

                    prevLayerStart = currentLayerStart;
                }

                return result;
            }

            public outputNeuron[] GenerateOutputs(int countOut)
            {
                if (countOut <= 0) return [];

                var rnd = Random.Shared;
                var result = new outputNeuron[countOut];

                // Ищем начало последнего скрытого слоя без FindAll и лишних списков
                var hiddens = _agent.hiddenNeurons;
                int lastLayerStart = 0;
                int lastLayerCount = 0;

                if (hiddens.Length > 0)
                {
                    int lastLayerId = hiddens[^1].IDhid;
                    // Идём с конца массива, пока не встретим предыдущий слой
                    int idx = hiddens.Length - 1;
                    while (idx >= 0 && hiddens[idx].IDhid == lastLayerId)
                    {
                        idx--;
                    }
                    lastLayerStart = idx + 1;
                    lastLayerCount = hiddens.Length - lastLayerStart;
                }

                for (int i = 0; i < countOut; i++)
                {
                    BaseNeuron parent = lastLayerCount > 0
                        ? hiddens[lastLayerStart + rnd.Next(lastLayerCount)]
                        : _agent.inputNeurons[rnd.Next(_agent.inputNeurons.Length)];

                    var (dx, dy, dz) = GetRandomSphereOffset(MaxDistance);
                    result[i] = new outputNeuron(parent.X + dx, parent.Y + dy, parent.Z + dz);
                }

                return result;
            }
        }
    }
}
