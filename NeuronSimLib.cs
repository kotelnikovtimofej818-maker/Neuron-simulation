using System.IO;
using System.Linq;
//using System.Security.Cryptography.X509Certificates;
//using System.Windows;
using Random = System.Random;
using System;
using System.Collections.Generic;

namespace NeuronSim {
    public class Neuron
    {
        public List<inputNeuron> inputNeurons = new List<inputNeuron>(){};
        public List<List<hiddenNeuron>> hiddenNeurons = new List<List<hiddenNeuron>>(){};
        public List<outputNeuron> outputNeurons = new List<outputNeuron>(){};

        public List<dopaminInputNeuron> dopaminInputNeurons = new List<dopaminInputNeuron>(){};
        public List<List<dopaminHiddenNeuron>> dopaminHiddenNeurons = new List<List<dopaminHiddenNeuron>>(){};
        public List<dopaminOutputNeuron> dopaminOutputNeurons = new List<dopaminOutputNeuron>(){};

        public static Random rnd = new Random();//rand.NextDouble() * 2.0 - 1.0;

        public static float maxDistance = 4f;//максимвльная дистанция между нейронами

        //размер поля
        public static float poleX = 10;
        public static float poleY = 0;
        public static float poleZ = 10;

        //ячейки для рандомных координат
        public static float randX;
        public static float randY;
        public static float randZ;  



        //типы нейронов
        public class inputNeuron
        {
            public float x;
            public float y;
            public float z;
            public double value;

            //конструктор
            public inputNeuron(float startX, float startY, float startZ)
            {
                x = startX;
                y = startY;
                z = startZ;
                value = 0;
            }
        }
        public class hiddenNeuron
        {
            public int IDhid;
            public float x;
            public float y;
            public float z;
            public double alpha = 0;
            public float energy = 1;

            public string funcActive = "";
            public List<double> inputsWeights = new List<double>();
            public List<double> hiddenWeights = new List<double>();
            public List<int> inputIdWeights = new List<int>();
            public List<List<int>> hiddenIdWeights = new List<List<int>>();
            public double value;
            public double delta = 0;
            public hiddenNeuron(int idhid, float startX, float startY, float startZ)
            {
                IDhid = idhid;
                x = startX;
                y = startY;
                z = startZ;
                value = 0;
            }
        }
        public class outputNeuron
        {
            public float x;
            public float y;
            public float z;
            public double alpha = 0;
            public List<double> inputsWeights = new List<double>();
            public List<double> hiddenWeights = new List<double>();
            public List<double> dopaminWeights = new List<double>();
            public List<int> inputIdWeights = new List<int>();
            public List<List<int>> hiddenIdWeights = new List<List<int>>();
            public List<int> dopaminIdWeigths = new List<int>();
            public double value;
            public double delta = 0;
            public outputNeuron(float startX, float startY, float startZ)
            {
                x = startX;
                y = startY;
                z = startZ;
                value = 0;
            }
        }

        //дофаминовые нейрононы
        public class dopaminInputNeuron
        {
            public float x;
            public float y;
            public float z;
            public double alpha = 0;
            public double value;

            public dopaminInputNeuron(float startX, float startY, float startZ)
            {
                x = startX;
                y = startY;
                z = startZ;
                value = 0;
            }
        }
        public class dopaminHiddenNeuron
        {
            public int IDhid;
            public float x;
            public float y;
            public float z;
            public double alpha = 0;
            public List<double> inputsWeights = new List<double>();
            public List<double> hiddenWeights = new List<double>();
            public List<double> outputWeights = new List<double>();
            public List<int> inputIdWeights = new List<int>();
            public List<List<int>> hiddenIdWeights = new List<List<int>>();
            public List<int> outputIdWeights = new List<int>();
            public double value;
            public double delta = 0;
            public dopaminHiddenNeuron(int idhid, float startX, float startY, float startZ)
            {
                IDhid = idhid;
                x = startX;
                y = startY;
                z = startZ;
                value = 0;
            }
        }
        public class dopaminOutputNeuron
        {
            public float x;
            public float y;
            public float z;
            public double alpha = 0;
            public List<double> inputsWeights = new List<double>();
            public List<double> dopaminInputsWeights = new List<double>();
            public List<double> hiddenWeights = new List<double>();
            public List<double> outputWeights = new List<double>();
            public List<int> inputIdWeights = new List<int>();
            public List<int> dopaminInputsIdWeight = new List<int>();
            public List<List<int>> hiddenIdWeights = new List<List<int>>();
            public List<int> outputsIdWeights = new List<int>();
            public double value;
            public double delta = 0;
            public dopaminOutputNeuron(float startX, float startY, float startZ)
            {
                x = startX;
                y = startY;
                z = startZ;
                value = 0;
            }
        }
        
        static void DrawProgressBar(
            int progress,
            int total,
            int barSize)
        {
            // Вычисляем проценты и количество заполненных блоков
            int percentage = progress * 100 / total;
            int filledBlocks = progress * barSize / total;

            // Создаем строку прогресс-бара
            string bar = new string('█', filledBlocks) + new string('░', barSize - filledBlocks);

            // Печатаем строку. \r возвращает курсор в начало строки
            Console.Write($"\r[{bar}] {percentage}%");
        }



        public networkOpertion Operations { get; }
        public networkTraining Training { get; }
        public neuronGeneration Generation { get; }

        public Neuron()
        {
            Operations = new networkOpertion(this);
            Training = new networkTraining(this);
            Generation = new neuronGeneration(this);
        }


        public class networkTraining
        {
            private readonly Neuron _agent;
            public networkTraining(Neuron agent) => _agent = agent;

            private static double Clip(double val) => Math.Max(-1.0, Math.Min(1.0, double.IsNaN(val) ? 0.0 : val));

            public void deebLearn(
                double[] inputs,
                double[] target) 
            {
                List<double> pred = _agent.Operations.forwardNetwork(inputs);

                for(int n = 0; n < pred.Count; n++)
                {
                    _agent.outputNeurons[n].delta = Clip(pred[n] - target[n]);
                }

                for(int n = 0; n < _agent.outputNeurons.Count; n++)
                {
                    for(int b = 0; b < _agent.outputNeurons[n].hiddenWeights.Count; b++)
                    {
                        _agent.hiddenNeurons[_agent.outputNeurons[n].hiddenIdWeights[b][0]][_agent.outputNeurons[n].hiddenIdWeights[b][1]].delta += _agent.outputNeurons[n].delta * _agent.outputNeurons[n].hiddenWeights[b];
                    }
                }

                for(int n = _agent.hiddenNeurons.Count - 1; n >= 0; n--)
                {
                    for(int b = 0; b < _agent.hiddenNeurons[n].Count; b++)
                    {
                        _agent.hiddenNeurons[n][b].delta = Clip(_agent.hiddenNeurons[n][b].delta);
                        for(int h = 0; h < _agent.hiddenNeurons[n][b].hiddenWeights.Count; h++)
                        {
                            _agent.hiddenNeurons[_agent.hiddenNeurons[n][b].hiddenIdWeights[h][0]][_agent.hiddenNeurons[n][b].hiddenIdWeights[h][1]].delta += _agent.hiddenNeurons[n][b].delta * _agent.hiddenNeurons[n][b].hiddenWeights[h];
                        }
                    }
                }

                for(int n = 0; n < _agent.outputNeurons.Count; n++)
                {
                    for(int b = 0; b < _agent.outputNeurons[n].inputIdWeights.Count; b++)
                    {
                        _agent.outputNeurons[n].inputsWeights[b] -= _agent.outputNeurons[n].delta * _agent.inputNeurons[_agent.outputNeurons[n].inputIdWeights[b]].value * _agent.outputNeurons[n].alpha;
                    }
                    for(int b = 0; b < _agent.outputNeurons[n].hiddenIdWeights.Count; b++)
                    {
                        _agent.outputNeurons[n].hiddenWeights[b] -= _agent.outputNeurons[n].delta * _agent.hiddenNeurons[_agent.outputNeurons[n].hiddenIdWeights[b][0]][_agent.outputNeurons[n].hiddenIdWeights[b][1]].value * _agent.outputNeurons[n].alpha;
                    }
                }

                for(int n = 0; n < _agent.hiddenNeurons.Count; n++)
                {
                    for(int b = 0; b < _agent.hiddenNeurons[n].Count; b++)
                    {
                        for(int h = 0; h < _agent.hiddenNeurons[n][b].inputIdWeights.Count; h++)
                        {
                            _agent.hiddenNeurons[n][b].inputsWeights[h] -= _agent.hiddenNeurons[n][b].delta * _agent.inputNeurons[_agent.hiddenNeurons[n][b].inputIdWeights[h]].value * _agent.hiddenNeurons[n][b].alpha;
                        }

                        for(int h = 0; h < _agent.hiddenNeurons[n][b].hiddenIdWeights.Count; h++)
                        {
                            _agent.hiddenNeurons[n][b].hiddenWeights[h] -= _agent.hiddenNeurons[n][b].delta * _agent.hiddenNeurons[_agent.hiddenNeurons[n][b].hiddenIdWeights[h][0]][_agent.hiddenNeurons[n][b].hiddenIdWeights[h][1]].value * _agent.hiddenNeurons[n][b].alpha;
                        }
                    }
                }
                _agent.Operations.clearance(); 
            }
            
            public void dopaminDeepLearn(
                double[] inputs)
            {
                List<double> pred = _agent.Operations.dopaminForwardNetwork(inputs);

                for(int n = 0; n < _agent.dopaminOutputNeurons.Count; n++)
                {
                    for(int b = 0; b < _agent.dopaminOutputNeurons[n].dopaminInputsIdWeight.Count; b++)
                    {
                        _agent.dopaminOutputNeurons[n].delta += _agent.dopaminOutputNeurons[n].value - _agent.dopaminInputNeurons[_agent.dopaminOutputNeurons[n].dopaminInputsIdWeight[b]].value * _agent.dopaminOutputNeurons[n].dopaminInputsWeights[b];
                    }
                    _agent.dopaminOutputNeurons[n].delta = Clip(_agent.dopaminOutputNeurons[n].delta);
                }

                for(int n = 0; n < _agent.dopaminOutputNeurons.Count; n++)
                {
                    for(int b = 0; b < _agent.dopaminOutputNeurons[n].hiddenWeights.Count; b++)
                    {
                        _agent.dopaminHiddenNeurons[_agent.dopaminOutputNeurons[n].hiddenIdWeights[b][0]][_agent.dopaminOutputNeurons[n].hiddenIdWeights[b][1]].delta += _agent.dopaminOutputNeurons[n].delta * _agent.dopaminOutputNeurons[n].hiddenWeights[b];
                    }
                }

                for(int n = _agent.dopaminHiddenNeurons.Count - 1; n >= 0; n--)
                {
                    for(int b = 0; b < _agent.dopaminHiddenNeurons[n].Count; b++)
                    {
                        _agent.dopaminHiddenNeurons[n][b].delta = Clip(_agent.dopaminHiddenNeurons[n][b].delta);
                        for(int h = 0; h < _agent.dopaminHiddenNeurons[n][b].hiddenWeights.Count; h++)
                        {
                            _agent.dopaminHiddenNeurons[_agent.dopaminHiddenNeurons[n][b].hiddenIdWeights[h][0]][_agent.dopaminHiddenNeurons[n][b].hiddenIdWeights[h][1]].delta += _agent.dopaminHiddenNeurons[n][b].delta * _agent.dopaminHiddenNeurons[n][b].hiddenWeights[h];
                        }
                    }
                }

                for(int n = 0; n < _agent.dopaminOutputNeurons.Count; n++)
                {
                    for(int b = 0; b < _agent.dopaminOutputNeurons[n].inputIdWeights.Count; b++)
                    {
                        _agent.dopaminOutputNeurons[n].inputsWeights[b] -= _agent.dopaminOutputNeurons[n].delta * _agent.inputNeurons[_agent.dopaminOutputNeurons[n].inputIdWeights[b]].value * _agent.dopaminOutputNeurons[n].alpha;
                    }
                    for(int b = 0; b < _agent.dopaminOutputNeurons[n].hiddenIdWeights.Count; b++)
                    {
                        _agent.dopaminOutputNeurons[n].hiddenWeights[b] -= _agent.dopaminOutputNeurons[n].delta * _agent.dopaminHiddenNeurons[_agent.dopaminOutputNeurons[n].hiddenIdWeights[b][0]][_agent.dopaminOutputNeurons[n].hiddenIdWeights[b][1]].value * _agent.dopaminOutputNeurons[n].alpha;
                    }
                }

                for(int n = 0; n < _agent.dopaminHiddenNeurons.Count; n++)
                {
                    for(int b = 0; b < _agent.dopaminHiddenNeurons[n].Count; b++)
                    {
                        for(int h = 0; h < _agent.dopaminHiddenNeurons[n][b].inputIdWeights.Count; h++)
                        {
                            _agent.dopaminHiddenNeurons[n][b].inputsWeights[h] -= _agent.dopaminHiddenNeurons[n][b].delta * _agent.inputNeurons[_agent.dopaminHiddenNeurons[n][b].inputIdWeights[h]].value * _agent.dopaminHiddenNeurons[n][b].alpha;
                        }

                        for(int h = 0; h < _agent.dopaminHiddenNeurons[n][b].hiddenIdWeights.Count; h++)
                        {
                            _agent.dopaminHiddenNeurons[n][b].hiddenWeights[h] -= _agent.dopaminHiddenNeurons[n][b].delta * _agent.dopaminHiddenNeurons[_agent.dopaminHiddenNeurons[n][b].hiddenIdWeights[h][0]][_agent.dopaminHiddenNeurons[n][b].hiddenIdWeights[h][1]].value * _agent.dopaminHiddenNeurons[n][b].alpha;
                        }
                    }
                }
                _agent.Operations.clearance();
            }
            
            public void dopaminRL(
                double[] inputs, double alpha = 0.01d)
            {
                List<double> pred = _agent.Operations.forwardNetwork(inputs);
                List<double> reward = _agent.Operations.dopaminForwardNetwork(inputs);

                for(int n = 0; n < pred.Count; n++)
                {
                    double totalDopaminSignal = 0;
                    for (int i = 0; i < _agent.outputNeurons[n].dopaminIdWeigths.Count; i++)
                    {
                        int dopaminIndex = _agent.outputNeurons[n].dopaminIdWeigths[i]; 
                        totalDopaminSignal += reward[dopaminIndex] * _agent.outputNeurons[n].dopaminWeights[i];
                    }

                    double act = activationFunction.Sigmoid(pred[n]);
                    _agent.outputNeurons[n].delta = Clip(totalDopaminSignal * (act * (1.0 - act)));
                }

                for(int n = 0; n < _agent.outputNeurons.Count; n++)
                {
                    for(int b = 0; b < _agent.outputNeurons[n].hiddenWeights.Count; b++)
                    {
                        _agent.hiddenNeurons[_agent.outputNeurons[n].hiddenIdWeights[b][0]][_agent.outputNeurons[n].hiddenIdWeights[b][1]].delta += _agent.outputNeurons[n].delta * _agent.outputNeurons[n].hiddenWeights[b];
                    }
                }

                for(int n = _agent.hiddenNeurons.Count - 1; n >= 0; n--)
                {
                    for(int b = 0; b < _agent.hiddenNeurons[n].Count; b++)
                    {
                        _agent.hiddenNeurons[n][b].delta = Clip(_agent.hiddenNeurons[n][b].delta);
                        for(int h = 0; h < _agent.hiddenNeurons[n][b].hiddenWeights.Count; h++)
                        {
                            _agent.hiddenNeurons[_agent.hiddenNeurons[n][b].hiddenIdWeights[h][0]][_agent.hiddenNeurons[n][b].hiddenIdWeights[h][1]].delta += _agent.hiddenNeurons[n][b].delta * _agent.hiddenNeurons[n][b].hiddenWeights[h];
                        }
                    }
                }
                for(int n = 0; n < _agent.outputNeurons.Count; n++)
                {
                    for(int b = 0; b < _agent.outputNeurons[n].inputIdWeights.Count; b++)
                    {
                        _agent.outputNeurons[n].inputsWeights[b] += _agent.outputNeurons[n].delta * _agent.inputNeurons[_agent.outputNeurons[n].inputIdWeights[b]].value * alpha;
                    }
                    for(int b = 0; b < _agent.outputNeurons[n].hiddenIdWeights.Count; b++)
                    {
                        _agent.outputNeurons[n].hiddenWeights[b] += _agent.outputNeurons[n].delta * _agent.hiddenNeurons[_agent.outputNeurons[n].hiddenIdWeights[b][0]][_agent.outputNeurons[n].hiddenIdWeights[b][1]].value * alpha;
                    }
                }
                for(int n = 0; n < _agent.hiddenNeurons.Count; n++)
                {
                    for(int b = 0; b < _agent.hiddenNeurons[n].Count; b++)
                    {
                        for(int h = 0; h < _agent.hiddenNeurons[n][b].inputIdWeights.Count; h++)
                        {
                            _agent.hiddenNeurons[n][b].inputsWeights[h] += _agent.hiddenNeurons[n][b].delta * _agent.inputNeurons[_agent.hiddenNeurons[n][b].inputIdWeights[h]].value * alpha;
                        }
                        for(int h = 0; h < _agent.hiddenNeurons[n][b].hiddenIdWeights.Count; h++)
                        {
                            _agent.hiddenNeurons[n][b].hiddenWeights[h] += _agent.hiddenNeurons[n][b].delta * _agent.hiddenNeurons[_agent.hiddenNeurons[n][b].hiddenIdWeights[h][0]][_agent.hiddenNeurons[n][b].hiddenIdWeights[h][1]].value * alpha;
                        }
                    }
                }
                _agent.Operations.clearance();
            }
        }

        public class networkOpertion //опирации над сетью
        {
            private readonly Neuron _agent;
            public networkOpertion(Neuron agent) => _agent = agent;

            public static double searchingConnections(
                double x1, double y1, double z1,
                double x2, double y2, double z2)
            {
                double deltaX = x1-x2;
                double deltaY = y1-y2;
                double deltaZ = z1-z2;
                        
                double distance = Math.Sqrt(deltaX*deltaX+deltaY*deltaY+deltaZ*deltaZ);
                return distance;
            }
            public void clearance()
            {
                for(int i = 0; i < _agent.inputNeurons.Count; i++)
                {
                    _agent.inputNeurons[i].value = 0;
                }
                for(int i = 0; i < _agent.hiddenNeurons.Count; i++)
                {
                    for(int j = 0; j < _agent.hiddenNeurons[i].Count; j++)
                    {
                        _agent.hiddenNeurons[i][j].value = 0;
                        _agent.hiddenNeurons[i][j].delta = 0;  
                    }
                }
                for(int i = 0; i < _agent.outputNeurons.Count; i++)
                {
                    _agent.outputNeurons[i].value = 0;
                    _agent.outputNeurons[i].delta = 0;
                }

                for(int i = 0; i < _agent.dopaminInputNeurons.Count; i++)
                {
                    _agent.dopaminInputNeurons[i].value = 0;
                }
                for(int i = 0; i < _agent.dopaminHiddenNeurons.Count; i++)
                {
                    for(int j = 0; j < _agent.dopaminHiddenNeurons[i].Count; j++)
                    {
                        _agent.dopaminHiddenNeurons[i][j].value = 0;
                        _agent.dopaminHiddenNeurons[i][j].delta = 0;  
                    }
                }
                for(int i = 0; i < _agent.dopaminOutputNeurons.Count; i++)
                {
                    _agent.dopaminOutputNeurons[i].value = 0;
                    _agent.dopaminOutputNeurons[i].delta = 0;
                }
            }
            public void optimization()
            {
                _agent.Operations.forwardNetwork(new double[]{1, 1});
                List<List<hiddenNeuron>> list = new List<List<hiddenNeuron>>();
                for(int i = 0; i < _agent.hiddenNeurons.Count; i++)
                {
                    List<hiddenNeuron> listG = new List<hiddenNeuron>();
                    for(int j = 0; j < _agent.hiddenNeurons[i].Count; j++)
                    {
                        if(_agent.hiddenNeurons[i][j].energy >= 1)
                        {
                            listG.Add(_agent.hiddenNeurons[i][j]);
                        }
                    }
                    list.Add(listG);
                }
                _agent.hiddenNeurons = list;
                _agent.Operations.clearance();
            }
            public void seekConection()
            {

                //поиск связей для выходного слоя
                for(int i=0;i<_agent.outputNeurons.Count; i++)
                {
                    //удаления всеов

                    //вход
                    _agent.outputNeurons[i].inputsWeights = new List<double>();
                    _agent.outputNeurons[i].inputIdWeights = new List<int>();

                    //скрытый
                    _agent.outputNeurons[i].hiddenWeights = new List<double>();
                    _agent.outputNeurons[i].hiddenIdWeights = new List<List<int>>();

                    //дофамин
                    _agent.outputNeurons[i].dopaminWeights = new List<double>();
                    _agent.outputNeurons[i].dopaminIdWeigths = new List<int>();

                    //координаты выхода
                    double outX = _agent.outputNeurons[i].x;
                    double outY = _agent.outputNeurons[i].y;
                    double outZ = _agent.outputNeurons[i].z;
                    //входной слой
                    for(int j=0; j<_agent.inputNeurons.Count; j++)
                    {   
                        //координаты входа
                        double inX = _agent.inputNeurons[j].x;
                        double inY = _agent.inputNeurons[j].y;
                        double inZ = _agent.inputNeurons[j].z;

                        if(searchingConnections(outX, outY, outZ, inX, inY, inZ)<=maxDistance)
                        {
                            _agent.outputNeurons[i].inputIdWeights.Add(j);
                            _agent.outputNeurons[i].inputsWeights.Add(rnd.NextDouble()*2-1);
                        }
                    }
                    //скрытый слой
                    for(int j=0; j<_agent.hiddenNeurons.Count; j++)
                    {
                        for(int n = 0; n<_agent.hiddenNeurons[j].Count; n++)
                        {
                            //координаты входа
                            double inX = _agent.hiddenNeurons[j][n].x;
                            double inY = _agent.hiddenNeurons[j][n].y;
                            double inZ = _agent.hiddenNeurons[j][n].z;

                            if(searchingConnections(outX, outY, outZ, inX, inY, inZ)<=maxDistance)
                            {
                                _agent.outputNeurons[i].hiddenIdWeights.Add(new List<int>{j, n});
                                _agent.outputNeurons[i].hiddenWeights.Add(rnd.NextDouble()*2-1);
                            }
                        }  
                    }
                    
                    for(int j = 0; j<_agent.dopaminOutputNeurons.Count; j++)
                    {
                            //координаты входа
                            double inX = _agent.dopaminOutputNeurons[j].x;
                            double inY = _agent.dopaminOutputNeurons[j].y;
                            double inZ = _agent.dopaminOutputNeurons[j].z;

                            if(searchingConnections(outX, outY, outZ, inX, inY, inZ)<=maxDistance)
                            {
                                _agent.outputNeurons[i].dopaminIdWeigths.Add(j);
                                _agent.outputNeurons[i].dopaminWeights.Add(rnd.NextDouble()*2-1);
                                _agent.dopaminOutputNeurons[j].outputsIdWeights.Add(i);
                                _agent.dopaminOutputNeurons[j].outputWeights.Add(1);
                            }
                    }
                    DrawProgressBar(i+1, _agent.outputNeurons.Count, 30);
                }
                Console.WriteLine(" ");
                //поиск связей для скрытых слоёв
                for(int i=0; i<_agent.hiddenNeurons.Count; i++)
                {
                    for(int n = 0; n < _agent.hiddenNeurons[i].Count; n++)
                    {
                        //удаления всеов

                        //вход
                        _agent.hiddenNeurons[i][n].inputsWeights = new List<double>();
                        _agent.hiddenNeurons[i][n].inputIdWeights = new List<int>();

                        //скрытый
                        _agent.hiddenNeurons[i][n].hiddenWeights = new List<double>();
                        _agent.hiddenNeurons[i][n].hiddenIdWeights = new List<List<int>>();

                        double outX = _agent.hiddenNeurons[i][n].x;
                        double outY = _agent.hiddenNeurons[i][n].y;
                        double outZ = _agent.hiddenNeurons[i][n].z;
                        for(int j = 0; j<_agent.inputNeurons.Count; j++)
                        {
                            double inX = _agent.inputNeurons[j].x;
                            double inY = _agent.inputNeurons[j].y;
                            double inZ = _agent.inputNeurons[j].z;

                            if(searchingConnections(outX, outY, outZ, inX, inY, inZ)<maxDistance)
                            {
                                _agent.hiddenNeurons[i][n].inputIdWeights.Add(j);
                                _agent.hiddenNeurons[i][n].inputsWeights.Add(rnd.NextDouble()*2-1);
                            }
                        }
                        for(int j = n; j < _agent.hiddenNeurons.Count; j++)
                        {
                            for(int b = 0; b < _agent.hiddenNeurons[j].Count; b++)
                            {
                                if(_agent.hiddenNeurons[i][n].IDhid > _agent.hiddenNeurons[j][b].IDhid)
                                {
                                    double inX = _agent.hiddenNeurons[j][b].x;
                                    double inY = _agent.hiddenNeurons[j][b].y;
                                    double inZ = _agent.hiddenNeurons[j][b].z;

                                    if(searchingConnections(outX, outY, outZ, inX, inY, inZ)<maxDistance)
                                    {
                                        _agent.hiddenNeurons[i][n].hiddenIdWeights.Add(new List<int>{j, b});
                                        _agent.hiddenNeurons[i][n].hiddenWeights.Add(rnd.NextDouble()*2-1);
                                    }
                                }
                            }  
                        }
                    }
                    
                    DrawProgressBar(i+1, _agent.hiddenNeurons.Count, 30);
                }
                Console.WriteLine(" ");
                //поиск связей для дофаминовой системы
                for(int i = 0; i<_agent.dopaminOutputNeurons.Count; i++)
                {
                    //удаления всеов

                    //вход
                    _agent.dopaminOutputNeurons[i].inputsWeights = new List<double>();
                    _agent.dopaminOutputNeurons[i].inputIdWeights = new List<int>();

                    //скрытый
                    _agent.dopaminOutputNeurons[i].hiddenWeights = new List<double>();
                    _agent.dopaminOutputNeurons[i].hiddenIdWeights = new List<List<int>>();

                    //дофамин
                    _agent.dopaminOutputNeurons[i].dopaminInputsWeights = new List<double>();
                    _agent.dopaminOutputNeurons[i].dopaminInputsIdWeight = new List<int>();

                    //координаты выхода
                    double outX = _agent.dopaminOutputNeurons[i].x;
                    double outY = _agent.dopaminOutputNeurons[i].y;
                    double outZ = _agent.dopaminOutputNeurons[i].z;
                    //входной слой
                    for(int j=0; j<_agent.inputNeurons.Count; j++)
                    {   
                        //координаты входа
                        double inX = _agent.inputNeurons[j].x;
                        double inY = _agent.inputNeurons[j].y;
                        double inZ = _agent.inputNeurons[j].z;

                        //разница между координатоми
                        double deltaX = outX-inX;
                        double deltaY = outY-inY;
                        double deltaZ = outZ-inZ;
                        
                        double distance = Math.Sqrt(deltaX*deltaX+deltaY*deltaY+deltaZ*deltaZ);
                        if(distance<=maxDistance)
                        {
                            _agent.dopaminOutputNeurons[i].inputIdWeights.Add(j);
                            _agent.dopaminOutputNeurons[i].inputsWeights.Add(rnd.NextDouble()*2-1);
                        }
                    }
                    //скрытый слой
                    for(int j=0; j<_agent.dopaminHiddenNeurons.Count; j++)
                    {
                        for(int n = 0; n<_agent.dopaminHiddenNeurons[j].Count; n++)
                        {
                            //координаты входа
                            double inX = _agent.dopaminHiddenNeurons[j][n].x;
                            double inY = _agent.dopaminHiddenNeurons[j][n].y;
                            double inZ = _agent.dopaminHiddenNeurons[j][n].z;

                            //разница между координатоми
                            double deltaX = outX-inX;
                            double deltaY = outY-inY;
                            double deltaZ = outZ-inZ;
                            
                            double distance = Math.Sqrt(deltaX*deltaX+deltaY*deltaY+deltaZ*deltaZ);
                            if(distance<=maxDistance)
                            {
                                _agent.dopaminOutputNeurons[i].hiddenIdWeights.Add(new List<int>{j, n});
                                _agent.dopaminOutputNeurons[i].hiddenWeights.Add(rnd.NextDouble()*2-1);
                            }
                        }  
                        
                    }
                    
                    for(int j = 0; j < _agent.dopaminInputNeurons.Count; j++)
                    {
                        //координаты входа
                        double inX = _agent.dopaminInputNeurons[j].x;
                        double inY = _agent.dopaminInputNeurons[j].y;
                        double inZ = _agent.dopaminInputNeurons[j].z;

                        //разница между координатоми
                        double deltaX = outX-inX;
                        double deltaY = outY-inY;
                        double deltaZ = outZ-inZ;
                        
                        double distance = Math.Sqrt(deltaX*deltaX+deltaY*deltaY+deltaZ*deltaZ);
                        if(distance<=maxDistance)
                        {
                            _agent.dopaminOutputNeurons[i].dopaminInputsIdWeight.Add(j);
                            _agent.dopaminOutputNeurons[i].dopaminInputsWeights.Add(rnd.NextDouble()*2-1);
                        }
                    }

                    DrawProgressBar(i+1, _agent.dopaminOutputNeurons.Count, 30);
                }
                Console.WriteLine(" ");
                for(int i = 0; i<_agent.dopaminHiddenNeurons.Count; i++)
                {

                    for(int n = 0; n < _agent.dopaminHiddenNeurons[i].Count; n++)
                    {
                        //удаления всеов

                        //вход
                        _agent.dopaminHiddenNeurons[i][n].inputsWeights = new List<double>();
                        _agent.dopaminHiddenNeurons[i][n].inputIdWeights = new List<int>();

                        //скрытый
                        _agent.dopaminHiddenNeurons[i][n].hiddenWeights = new List<double>();
                        _agent.dopaminHiddenNeurons[i][n].hiddenIdWeights = new List<List<int>>();

                        //выход
                        _agent.dopaminHiddenNeurons[i][n].outputWeights = new List<double>();
                        _agent.dopaminHiddenNeurons[i][n].outputIdWeights = new List<int>();

                        double outX = _agent.dopaminHiddenNeurons[i][n].x;
                        double outY = _agent.dopaminHiddenNeurons[i][n].y;
                        double outZ = _agent.dopaminHiddenNeurons[i][n].z;
                        for(int j = 0; j<_agent.inputNeurons.Count; j++)
                        {
                            double inX = _agent.inputNeurons[j].x;
                            double inY = _agent.inputNeurons[j].y;
                            double inZ = _agent.inputNeurons[j].z;

                            double deltaX = outX-inX;
                            double deltaY = outY-inY;
                            double deltaZ = outZ-inZ;

                            double distance = Math.Sqrt(deltaX*deltaX+deltaY*deltaY+deltaZ*deltaZ);
                            if(distance<maxDistance)
                            {
                                _agent.dopaminHiddenNeurons[i][n].inputIdWeights.Add(j);
                                _agent.dopaminHiddenNeurons[i][n].inputsWeights.Add(rnd.NextDouble()*2-1);
                            }
                        }
                        for(int j = n; j < _agent.dopaminHiddenNeurons.Count; j++)
                        {
                            for(int b = 0; b < _agent.dopaminHiddenNeurons[j].Count; b++)
                            {
                                if(_agent.dopaminHiddenNeurons[i][n].IDhid > _agent.dopaminHiddenNeurons[j][b].IDhid)
                                {
                                    double inX = _agent.dopaminHiddenNeurons[j][b].x;
                                    double inY = _agent.dopaminHiddenNeurons[j][b].y;
                                    double inZ = _agent.dopaminHiddenNeurons[j][b].z;

                                    double deltaX = outX-inX;
                                    double deltaY = outY-inY;
                                    double deltaZ = outZ-inZ;

                                    double distance = Math.Sqrt(deltaX*deltaX+deltaY*deltaY+deltaZ*deltaZ);
                                    if(distance<maxDistance)
                                    {
                                        _agent.dopaminHiddenNeurons[i][n].hiddenIdWeights.Add(new List<int>{j, b});
                                        _agent.dopaminHiddenNeurons[i][n].hiddenWeights.Add(rnd.NextDouble()*2-1);
                                    }
                                }
                            }  
                        }
                        for(int j = 0; j<_agent.outputNeurons.Count; j++)
                        {
                            double inX = _agent.outputNeurons[j].x;
                            double inY = _agent.outputNeurons[j].y;
                            double inZ = _agent.outputNeurons[j].z;

                            double deltaX = outX-inX;
                            double deltaY = outY-inY;
                            double deltaZ = outZ-inZ;

                            double distance = Math.Sqrt(deltaX*deltaX+deltaY*deltaY+deltaZ*deltaZ);
                            if(distance<maxDistance)
                            {
                                _agent.dopaminHiddenNeurons[i][n].outputIdWeights.Add(j);
                                _agent.dopaminHiddenNeurons[i][n].outputWeights.Add(rnd.NextDouble()*2-1);
                            }
                        }
                        DrawProgressBar(i+1, _agent.dopaminHiddenNeurons.Count, 30);
                    }
                    
                    
                }
            }
            
            //примой проход
            public  List<double> forwardNetwork(
                double[] inputs)
            {
                List<double> output = new List<double>();//значения выходных нейронов после прямого прохода

                //приписываем значение каторые нам нужны
                for(int i = 0; i<inputs.Length; i++)
                {
                    _agent.inputNeurons[i].value = inputs[i];
                }
                //прямой проход
                for(int i = 0; i < _agent.outputNeurons.Count; i++)
                {
                    for(int j = 0; j < _agent.outputNeurons[i].inputIdWeights.Count; j++)
                    {
                        _agent.outputNeurons[i].value += _agent.inputNeurons[_agent.outputNeurons[i].inputIdWeights[j]].value*_agent.outputNeurons[i].inputsWeights[j];
                    }
                }
                //сркытый слой

                for(int i = 0; i < _agent.hiddenNeurons.Count; i++)
                {
                    
                    for(int n = 0; n < _agent.hiddenNeurons[i].Count; n++)
                    {
                        _agent.hiddenNeurons[i][n].energy = 0;
                        //от входов к скрытому слою
                        for(int j = 0; j < _agent.hiddenNeurons[i][n].inputIdWeights.Count; j++)
                        {
                            _agent.hiddenNeurons[i][n].value += _agent.hiddenNeurons[i][n].inputsWeights[j]*_agent.inputNeurons[_agent.hiddenNeurons[i][n].inputIdWeights[j]].value;
                        }
                        //от скрытого к скрытому
                        for(int j = 0; j < _agent.hiddenNeurons[i][n].hiddenIdWeights.Count; j++)
                        {
                            _agent.hiddenNeurons[i][n].value += _agent.hiddenNeurons[i][n].hiddenWeights[j]*_agent.hiddenNeurons[_agent.hiddenNeurons[i][n].hiddenIdWeights[j][0]][_agent.hiddenNeurons[i][n].hiddenIdWeights[j][1]].value;
                        }
                        if(_agent.hiddenNeurons[i][n].funcActive == "sigmoid")
                           _agent. hiddenNeurons[i][n].value = activationFunction.Sigmoid(_agent.hiddenNeurons[i][n].value);
                        if(_agent.hiddenNeurons[i][n].funcActive == "relu")
                            _agent.hiddenNeurons[i][n].value = activationFunction.relu(_agent.hiddenNeurons[i][n].value);
                    
                    }
                    
                }
                    
                //выходной слой
                for(int i = 0; i < _agent.outputNeurons.Count; i++)
                {
                    for(int j = 0; j < _agent.outputNeurons[i].inputIdWeights.Count; j++)
                    {
                        _agent.outputNeurons[i].value += _agent.outputNeurons[i].inputsWeights[j]*_agent.inputNeurons[_agent.outputNeurons[i].inputIdWeights[j]].value;
                    }
                    for(int j = 0; j < _agent.outputNeurons[i].hiddenIdWeights.Count; j++)
                    {
                        _agent.outputNeurons[i].value += _agent.outputNeurons[i].hiddenWeights[j]*_agent.hiddenNeurons[_agent.outputNeurons[i].hiddenIdWeights[j][0]][_agent.outputNeurons[i].hiddenIdWeights[j][1]].value;
                    }
                }
                for(int i = 0; i < _agent.outputNeurons.Count; i++)
                {
                    output.Add(_agent.outputNeurons[i].value);
                }
                
                for(int i = 0; i < _agent.outputNeurons.Count; i++)
                {
                    for(int j = 0; j < _agent.outputNeurons[i].hiddenIdWeights.Count; j++)
                    {
                        _agent.hiddenNeurons[_agent.outputNeurons[i].hiddenIdWeights[j][0]][_agent.outputNeurons[i].hiddenIdWeights[j][1]].energy += 1;
                    }
                }
                for(int i = _agent.hiddenNeurons.Count-1; i >= 0; i--)
                {
                    for(int j = 0; j < _agent.hiddenNeurons[i].Count; j++)
                    {
                        for(int n = 0; n < _agent.hiddenNeurons[i][j].hiddenIdWeights.Count; n++)
                        {
                            _agent.hiddenNeurons[_agent.hiddenNeurons[i][j].hiddenIdWeights[n][0]][_agent.hiddenNeurons[i][j].hiddenIdWeights[n][1]].energy += _agent.hiddenNeurons[i][j].energy;
                        } 
                    }
                }
                
                return output;
            }
            public List<double> dopaminForwardNetwork(
                double[] inputs)
            {
                List<double> result = new List<double>();
                for(int i = 0; i < inputs.Length; i++)
                {
                    _agent.inputNeurons[i].value = inputs[i];
                }
                for(int i = 0; i < _agent.dopaminHiddenNeurons[0].Count; i++)
                {
                    for(int j = 0; j < _agent.dopaminHiddenNeurons[0][i].inputIdWeights.Count; j++)
                    {
                        _agent.dopaminHiddenNeurons[0][i].value += _agent.inputNeurons[_agent.dopaminHiddenNeurons[0][i].inputIdWeights[j]].value*_agent.dopaminHiddenNeurons[0][i].inputsWeights[j];
                    }
                    for(int j = 0; j < _agent.dopaminHiddenNeurons[0][i].outputIdWeights.Count; j++)
                    {
                        _agent.dopaminHiddenNeurons[0][i].value += _agent.outputNeurons[_agent.dopaminHiddenNeurons[0][i].outputIdWeights[j]].value*_agent.dopaminHiddenNeurons[0][i].outputIdWeights[j];
                    }
                }

                for(int i = 0; i < _agent.dopaminHiddenNeurons.Count; i++)
                {
                    for(int j = 0; j < _agent.dopaminHiddenNeurons[i].Count; j++)
                    {
                        for(int n = 0; n < _agent.dopaminHiddenNeurons[i][j].inputIdWeights.Count; n++)
                        {
                            _agent.dopaminHiddenNeurons[i][j].value += _agent.inputNeurons[_agent.dopaminHiddenNeurons[i][j].inputIdWeights[n]].value*_agent.dopaminHiddenNeurons[i][j].inputsWeights[n];
                        }
                        for(int n = 0; n < _agent.dopaminHiddenNeurons[i][j].hiddenIdWeights.Count; n++)
                        {
                            _agent.dopaminHiddenNeurons[i][j].value += _agent.dopaminHiddenNeurons[_agent.dopaminHiddenNeurons[i][j].hiddenIdWeights[n][0]][_agent.dopaminHiddenNeurons[i][j].hiddenIdWeights[n][0]].value*_agent.dopaminHiddenNeurons[i][j].hiddenWeights[n];
                        }
                        for(int n = 0; n < _agent.dopaminHiddenNeurons[i][j].outputIdWeights.Count; n++)
                        {
                            _agent.dopaminHiddenNeurons[i][j].value += _agent.outputNeurons[_agent.dopaminHiddenNeurons[i][j].outputIdWeights[n]].value*_agent.dopaminHiddenNeurons[i][j].outputIdWeights[n];
                        }
                    }
                }

                for(int i = 0; i < _agent.dopaminOutputNeurons.Count; i++)
                {
                    for(int j = 0; j < _agent.dopaminOutputNeurons[i].inputIdWeights.Count; j++)
                    {
                        _agent.outputNeurons[i].value += _agent.inputNeurons[_agent.dopaminOutputNeurons[i].inputIdWeights[j]].value*_agent.dopaminOutputNeurons[i].inputsWeights[j];
                    }
                    for(int j = 0; j < _agent.dopaminOutputNeurons[i].hiddenIdWeights.Count; j++)
                    {
                        _agent.dopaminOutputNeurons[i].value += _agent.dopaminHiddenNeurons[_agent.dopaminOutputNeurons[i].hiddenIdWeights[j][0]][_agent.dopaminOutputNeurons[i].hiddenIdWeights[j][0]].value*_agent.dopaminOutputNeurons[i].hiddenWeights[j];
                    }
                }
                for(int i = 0; i < _agent.dopaminOutputNeurons.Count; i++)
                {
                    result.Add(_agent.dopaminOutputNeurons[i].value);
                } 
                return result;
            }
        }
        
        public class neuronGeneration
        {    
            private readonly Neuron _agent;
            public neuronGeneration(Neuron agent) => _agent = agent;
            
            public void fullGeneration(int enuIn, List<int> enuHid, int enuOut, int enuDoIn, List<int> enuDoHid, int enuDoOut)
            {
                _agent.inputNeurons = generationInputs(enuIn);
                _agent.hiddenNeurons = generationHiddens(enuHid);
                _agent.outputNeurons = generationOutput(enuOut);

                _agent.dopaminHiddenNeurons = generationDopaminHiddens(enuDoHid);
                _agent.dopaminOutputNeurons = generationDopaminOutput(enuDoOut);
                _agent.dopaminInputNeurons = generationDopaminInputs(enuDoIn);
            }
            public List<inputNeuron> generationInputs(int enuIn)
            {
                List<inputNeuron> result = new List<inputNeuron>();
                randX = (float)rnd.NextDouble() * poleX - poleX/2;
                randY = (float)rnd.NextDouble() * poleY - poleY/2;
                randZ = (float)rnd.NextDouble() * poleZ - poleZ/2;

                inputNeuron neuronG = new inputNeuron(randX, randY, randZ);
                result.Add(neuronG);
                
                for(int i = 1; i < enuIn; i++)
                {
                    float deltaX = (float)rnd.NextDouble()*maxDistance-maxDistance/2;
                    float delatZ = (float)rnd.NextDouble()*MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)-MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)/2;
                    float deltaY = (float)rnd.NextDouble()*MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)-MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)/2;

                    randX = result[i-1].x + deltaX;
                    randY = result[i-1].y + deltaY;
                    randZ = result[i-1].z + delatZ;

                    neuronG = new inputNeuron(randX, randY, randZ);
                    result.Add(neuronG);
                }
                Console.WriteLine("Выходы созданы"); 
                return result;
            }
            public List<List<hiddenNeuron>> generationHiddens(List<int> enuHid)
            {
                
                //генерация скрытых
                List<List<hiddenNeuron>> result = new List<List<hiddenNeuron>>();
                List<hiddenNeuron> neurons = new List<hiddenNeuron>();

                int idnum = 0;
                int vbor = 0;

                for(int i = 0; i < enuHid[0]; i++)
                {
                    vbor = rnd.Next(_agent.inputNeurons.Count);

                    float deltaX = (float)rnd.NextDouble()*maxDistance-maxDistance/2;
                    float delatZ = (float)rnd.NextDouble()*MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)-MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)/2;
                    float deltaY = (float)rnd.NextDouble()*MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)-MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)/2;

                    randX = (float)(_agent.inputNeurons[vbor].x + deltaX);
                    randZ = (float)(_agent.inputNeurons[vbor].z + delatZ);
                    randY = (float)(_agent.inputNeurons[vbor].y + deltaY);

                    

                    hiddenNeuron neuronG = new hiddenNeuron(0, randX, randY, randZ);

                    int vbor2 = rnd.Next(1);
                    if(vbor2 == 0)
                        neuronG.funcActive = "sigmoid";
                    if(vbor2 == 1)
                        neuronG.funcActive = "relu";

                    neuronG.alpha = 0.01;//random.NextDouble();

                    neurons.Add(neuronG);
                    idnum++;
                }
                result.Add(neurons);
                for(int i = 1; i < enuHid.Count; i++)
                {
                    neurons = new List<hiddenNeuron>{};
                    for(int j = 0; j < enuHid[i]; j++)
                    {

                        vbor = rnd.Next(enuHid[i-1]);

                        float deltaX = (float)rnd.NextDouble()*maxDistance-maxDistance/2;
                        float delatZ = (float)rnd.NextDouble()*MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)-MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)/2;
                        float deltaY = (float)rnd.NextDouble()*MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)-MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)/2;

                        randX = (float)(result[i-1][vbor].x + deltaX);
                        randZ = (float)(result[i-1][vbor].z + delatZ);
                        randY = (float)(result[i-1][vbor].y + deltaY);

                        hiddenNeuron neuronG = new hiddenNeuron(i, randX, randY, randZ);
                        neuronG.alpha = 0.01;//random.NextDouble();
                        
                        neurons.Add(neuronG);
                        idnum++;
                    }
                    result.Add(neurons);
                }
                Console.WriteLine("Скрытые слои созданы");
                return result;
            }
            public List<outputNeuron> generationOutput(int enuOut)
            {
                int vbor1;
                int vbor2;
                List<outputNeuron> result = new List<outputNeuron>();

                for(int i = 0; i < enuOut; i++)
                {
                    if(_agent.hiddenNeurons.Any())
                    {

                        vbor1 = _agent.hiddenNeurons.Count-1;            
                        vbor2 = rnd.Next(_agent.hiddenNeurons[vbor1].Count);
                        float deltaX = (float)rnd.NextDouble()*maxDistance-maxDistance/2;
                        float delatZ = (float)rnd.NextDouble()*MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)-MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)/2;
                        float deltaY = (float)rnd.NextDouble()*MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)-MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)/2;

                        randX = _agent.hiddenNeurons[vbor1][vbor2].x + deltaX;
                        randZ = _agent.hiddenNeurons[vbor1][vbor2].z + delatZ;
                        randY = _agent.hiddenNeurons[vbor1][vbor2].y + deltaY;

                        outputNeuron neuronG = new outputNeuron(randX, randY, randZ);
                        neuronG.alpha = 0.01;//random.NextDouble();

                        result.Add(neuronG);
                    } else
                    {
                        vbor1 = rnd.Next(_agent.inputNeurons.Count);

                        float deltaX = (float)rnd.NextDouble()*maxDistance-maxDistance/2;
                        float delatZ = (float)rnd.NextDouble()*MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)-MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)/2;
                        float deltaY = (float)rnd.NextDouble()*MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)-MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)/2;

                        randX = _agent.inputNeurons[vbor1].x + deltaX;
                        randZ = _agent.inputNeurons[vbor1].z + delatZ;
                        randY = _agent.inputNeurons[vbor1].y + deltaY;

                        outputNeuron neuronG = new outputNeuron(randX, randY, randZ);
                        neuronG.alpha = 0.01;//random.NextDouble();
                        result.Add(neuronG);
                    }
                    

                    // Console.WriteLine($"вход {i} создан");
                }
                Console.WriteLine("Выходы созданы"); 
                return result;
            }
            public List<dopaminInputNeuron> generationDopaminInputs(int enuIn)
            {
                List<dopaminInputNeuron> result = new List<dopaminInputNeuron>();
                for(int i = 0; i < enuIn; i++)
                {
                    int vbor = rnd.Next(_agent.dopaminOutputNeurons.Count);
                    float deltaX = (float)rnd.NextDouble()*maxDistance-maxDistance/2;
                    float delatZ = (float)rnd.NextDouble()*MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)-MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)/2;
                    float deltaY = (float)rnd.NextDouble()*MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)-MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)/2;

                    randX = _agent.dopaminOutputNeurons[vbor].x + deltaX;
                    randY = _agent.dopaminOutputNeurons[vbor].y + deltaY;
                    randZ = _agent.dopaminOutputNeurons[vbor].z + delatZ;

                    dopaminInputNeuron neuronG = new dopaminInputNeuron(randX, randY, randZ);
                    
                    neuronG.alpha = rnd.NextDouble();

                    result.Add(neuronG);
                }
                return result;
            }
            public List<List<dopaminHiddenNeuron>> generationDopaminHiddens(List<int> enuHid)
            {
                //генерация скрытых
                List<List<dopaminHiddenNeuron>> result = new List<List<dopaminHiddenNeuron>>();
                List<dopaminHiddenNeuron> neurons = new List<dopaminHiddenNeuron>();

                int idnum = 0;
                int vbor1 = 0;
                int vbor2 = 0;

                for(int i = 0; i < enuHid[0]; i++)
                {
                    vbor2 = rnd.Next(2);
                    if(vbor2==1)
                    {
                        vbor1 = rnd.Next(_agent.inputNeurons.Count);

                        float deltaX = (float)rnd.NextDouble()*maxDistance-maxDistance/2;
                        float delatZ = (float)rnd.NextDouble()*MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)-MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)/2;
                        float deltaY = (float)rnd.NextDouble()*MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)-MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)/2;

                        randX = (float)(_agent.inputNeurons[vbor1].x + deltaX);
                        randZ = (float)(_agent.inputNeurons[vbor1].z + delatZ);
                        randY = (float)(_agent.inputNeurons[vbor1].y + deltaY);

                        dopaminHiddenNeuron neuronG = new dopaminHiddenNeuron(0, randX, randY, randZ);
                        neurons.Add(neuronG);
                        idnum++;
                    } else
                    {
                        vbor1 = rnd.Next(_agent.outputNeurons.Count);

                        float deltaX = (float)rnd.NextDouble()*maxDistance-maxDistance/2;
                        float delatZ = (float)rnd.NextDouble()*MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)-MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)/2;
                        float deltaY = (float)rnd.NextDouble()*MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)-MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)/2;

                        randX = (float)(_agent.outputNeurons[vbor1].x + deltaX);
                        randZ = (float)(_agent.outputNeurons[vbor1].z + delatZ);
                        randY = (float)(_agent.outputNeurons[vbor1].y + deltaY);

                        dopaminHiddenNeuron neuronG = new dopaminHiddenNeuron(0, randX, randY, randZ);
                        neuronG.alpha = rnd.NextDouble();

                        neurons.Add(neuronG);
                        idnum++;
                    }
                    
                }
                result.Add(neurons);
                for(int i = 1; i < enuHid.Count; i++)
                {
                    neurons = new List<dopaminHiddenNeuron>{};
                    for(int j = 0; j < enuHid[i]; j++)
                    {

                        vbor1 = rnd.Next(enuHid[i-1]);

                        float deltaX = (float)rnd.NextDouble()*maxDistance-maxDistance/2;
                        float delatZ = (float)rnd.NextDouble()*MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)-MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)/2;
                        float deltaY = (float)rnd.NextDouble()*MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)-MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)/2;

                        randX = (float)(result[i-1][vbor1].x + deltaX);
                        randZ = (float)(result[i-1][vbor1].z + delatZ);
                        randY = (float)(result[i-1][vbor1].y + deltaY);

                        dopaminHiddenNeuron neuronG = new dopaminHiddenNeuron(i, randX, randY, randZ);
                        neuronG.alpha = rnd.NextDouble();
                        
                        neurons.Add(neuronG);
                        idnum++;
                    }
                    result.Add(neurons);
                }
                return result;
            }
            public List<dopaminOutputNeuron> generationDopaminOutput(int enuOut)
            {
                int vbor1;
                int vbor2;
                List<dopaminOutputNeuron> result = new List<dopaminOutputNeuron>();
                for(int i = 0; i < enuOut; i++)
                {
                    
                    if(_agent.dopaminHiddenNeurons.Any())
                    {

                        vbor1 = _agent.dopaminHiddenNeurons.Count-1;            
                        vbor2 = rnd.Next(_agent.dopaminHiddenNeurons[vbor1].Count);
                        float deltaX = (float)rnd.NextDouble()*maxDistance-maxDistance/2;
                        float delatZ = (float)rnd.NextDouble()*MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)-MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)/2;
                        float deltaY = (float)rnd.NextDouble()*MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)-MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)/2;

                        randX = _agent.dopaminHiddenNeurons[vbor1][vbor2].x + deltaX;
                        randZ = _agent.dopaminHiddenNeurons[vbor1][vbor2].z + delatZ;
                        randY = _agent.dopaminHiddenNeurons[vbor1][vbor2].y + deltaY;

                        dopaminOutputNeuron neuronG = new dopaminOutputNeuron(randX, randY, randZ);
                        result.Add(neuronG);
                    } else
                    {
                        vbor1 = rnd.Next(_agent.inputNeurons.Count);

                        float deltaX = (float)rnd.NextDouble()*maxDistance-maxDistance/2;
                        float delatZ = (float)rnd.NextDouble()*MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)-MathF.Sqrt(maxDistance*maxDistance-deltaX*deltaX)/2;
                        float deltaY = (float)rnd.NextDouble()*MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)-MathF.Sqrt(MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)*MathF.Sqrt(deltaX*deltaX+delatZ*delatZ)+maxDistance*maxDistance)/2;

                        randX = _agent.inputNeurons[vbor1].x + deltaX;
                        randZ = _agent.inputNeurons[vbor1].z + delatZ;
                        randY = _agent.inputNeurons[vbor1].y + deltaY;

                        dopaminOutputNeuron neuronG = new dopaminOutputNeuron(randX, randY, randZ);
                        neuronG.alpha = rnd.NextDouble();
                        
                        result.Add(neuronG);
                    }
                    

                    // Console.WriteLine($"вход {i} создан");
                }
                Console.WriteLine("Критик создан"); 
                return result;
            }

            //скрещивание
            public void Crossover(
                Neuron parent1, 
                Neuron parent2, 
                double mutationRate = 0.1,        // Вероятность мутации параметра (10%)
                float posMutationStrength = 0.5f  // Сила сдвига координат X, Y, Z
            )
            {

                // 1. Входные нейроны
                int inCount = Math.Min(parent1.inputNeurons.Count, parent2.inputNeurons.Count);
                for (int i = 0; i < inCount; i++)
                {
                    var src = rnd.NextDouble() < 0.5 ? parent1.inputNeurons[i] : parent2.inputNeurons[i];
                    _agent.inputNeurons.Add(new inputNeuron(
                        MutateCoord(src.x, mutationRate, posMutationStrength),
                        MutateCoord(src.y, mutationRate, posMutationStrength),
                        MutateCoord(src.z, mutationRate, posMutationStrength)
                    ));
                }

                // 2. Скрытые слои
                int hidLayers = Math.Min(parent1.hiddenNeurons.Count, parent2.hiddenNeurons.Count);
                for (int i = 0; i < hidLayers; i++)
                {
                    var layer = new List<hiddenNeuron>();
                    int layerSize = Math.Min(parent1.hiddenNeurons[i].Count, parent2.hiddenNeurons[i].Count);
                    for (int j = 0; j < layerSize; j++)
                    {
                        var src = rnd.NextDouble() < 0.5 ? parent1.hiddenNeurons[i][j] : parent2.hiddenNeurons[i][j];
                        var h = new hiddenNeuron(
                            src.IDhid,
                            MutateCoord(src.x, mutationRate, posMutationStrength),
                            MutateCoord(src.y, mutationRate, posMutationStrength),
                            MutateCoord(src.z, mutationRate, posMutationStrength)
                        );
                        h.alpha = MutateDouble(src.alpha, mutationRate, 0.005);
                        h.funcActive = rnd.NextDouble() < mutationRate 
                            ? (rnd.Next(2) == 0 ? "sigmoid" : "relu") 
                            : src.funcActive;

                        layer.Add(h);
                    }
                    _agent.hiddenNeurons.Add(layer);
                }

                // 3. Выходные нейроны
                int outCount = Math.Min(parent1.outputNeurons.Count, parent2.outputNeurons.Count);
                for (int i = 0; i < outCount; i++)
                {
                    var src = rnd.NextDouble() < 0.5 ? parent1.outputNeurons[i] : parent2.outputNeurons[i];
                    var o = new outputNeuron(
                        MutateCoord(src.x, mutationRate, posMutationStrength),
                        MutateCoord(src.y, mutationRate, posMutationStrength),
                        MutateCoord(src.z, mutationRate, posMutationStrength)
                    );
                    o.alpha = MutateDouble(src.alpha, mutationRate, 0.005);
                    _agent.outputNeurons.Add(o);
                }

                // 4. Дофаминовая система (вход, скрытые, выход)
                int dopInCount = Math.Min(parent1.dopaminInputNeurons.Count, parent2.dopaminInputNeurons.Count);
                for (int i = 0; i < dopInCount; i++)
                {
                    var src = rnd.NextDouble() < 0.5 ? parent1.dopaminInputNeurons[i] : parent2.dopaminInputNeurons[i];
                    var di = new dopaminInputNeuron(
                        MutateCoord(src.x, mutationRate, posMutationStrength),
                        MutateCoord(src.y, mutationRate, posMutationStrength),
                        MutateCoord(src.z, mutationRate, posMutationStrength)
                    );
                    di.alpha = MutateDouble(src.alpha, mutationRate, 0.05);
                    _agent.dopaminInputNeurons.Add(di);
                }

                int dopHidLayers = Math.Min(parent1.dopaminHiddenNeurons.Count, parent2.dopaminHiddenNeurons.Count);
                for (int i = 0; i < dopHidLayers; i++)
                {
                    var layer = new List<dopaminHiddenNeuron>();
                    int layerSize = Math.Min(parent1.dopaminHiddenNeurons[i].Count, parent2.dopaminHiddenNeurons[i].Count);
                    for (int j = 0; j < layerSize; j++)
                    {
                        var src = rnd.NextDouble() < 0.5 ? parent1.dopaminHiddenNeurons[i][j] : parent2.dopaminHiddenNeurons[i][j];
                        var dh = new dopaminHiddenNeuron(
                            src.IDhid,
                            MutateCoord(src.x, mutationRate, posMutationStrength),
                            MutateCoord(src.y, mutationRate, posMutationStrength),
                            MutateCoord(src.z, mutationRate, posMutationStrength)
                        );
                        dh.alpha = MutateDouble(src.alpha, mutationRate, 0.05);
                        layer.Add(dh);
                    }
                    _agent.dopaminHiddenNeurons.Add(layer);
                }

                int dopOutCount = Math.Min(parent1.dopaminOutputNeurons.Count, parent2.dopaminOutputNeurons.Count);
                for (int i = 0; i < dopOutCount; i++)
                {
                    var src = rnd.NextDouble() < 0.5 ? parent1.dopaminOutputNeurons[i] : parent2.dopaminOutputNeurons[i];
                    var doOut = new dopaminOutputNeuron(
                        MutateCoord(src.x, mutationRate, posMutationStrength),
                        MutateCoord(src.y, mutationRate, posMutationStrength),
                        MutateCoord(src.z, mutationRate, posMutationStrength)
                    );
                    doOut.alpha = MutateDouble(src.alpha, mutationRate, 0.05);
                    _agent.dopaminOutputNeurons.Add(doOut);
                }

                // 5. Формируем новые связи и случайные веса на основе мутировавших координат
                _agent.Operations.seekConection();
            }

            private static float MutateCoord(float val, double rate, float strength)
            {
                if (rnd.NextDouble() < rate)
                    return val + (float)(rnd.NextDouble() * 2.0 - 1.0) * strength;
                return val;
            }

            private static double MutateDouble(double val, double rate, double strength)
            {
                if (rnd.NextDouble() < rate)
                    return Math.Max(0.0001, val + (rnd.NextDouble() * 2.0 - 1.0) * strength);
                return val;
            }

            
        }
        public class activationFunction
        {
            public static double Sigmoid(double x)
            {
                return 1.0 / (1.0 + Math.Exp(-x));
            }
            public static double relu(double x)
            {           
                return (x > 0 ? x : 0);
            }
        }
    } 
}