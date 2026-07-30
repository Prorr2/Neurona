#include <iostream>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <ctime>
#include <cstdio>
using namespace std;

struct TrainData_1w{
    double w_change;
    double b_change;
    double error;
    double output;
};

class Neurona_1w{
    private:
        double w = 1;
        double b = 0;
        double learning_rate = 0.001;
    public:

        //Forward pass
        double output(double input){
            return input * w + b;
        }
        
        TrainData_1w train(double input, double correct_output){
            TrainData_1w traindata;
            double output_ = output(input);
            traindata.output = output_;

            //Backpropagation for Weight
            double Error = 0.5 * pow((correct_output - output_), 2);
            traindata.error = Error;

            double Error_derivate = (correct_output - output_) * -1;
            double Output_derivate = input;

            //Chain rule for derivatives
            double gradient = Error_derivate * Output_derivate;
            double change = -1 * gradient * learning_rate;

            //Adjust weight
            w = w + change;
            traindata.w_change = change;


            //Backpropagation for Bias
            Output_derivate = 1;
            gradient = Error_derivate * Output_derivate;
            change = -1 * gradient * learning_rate;

            //Adjust Bias
            b = b + change;
            traindata.b_change = change;

            return traindata;
        }
};

//for this example the neuron does not require an activation function
/*
double sigmoide(double x){
    return (1 / (1 + exp(x * -1)));
}

double sigmoide_derivada(double x){
    return sigmoide(x) * (1- sigmoide(x));
}
*/

double celsius2farenheit(double celsius){

    return celsius * 1.8 + 32;
}

void graficar_error(const vector<double>& historial_error) {
    
    #ifdef _WIN32
        FILE* gnuplotPipe = _popen("gnuplot -persistent", "w");
    #else
        FILE* gnuplotPipe = popen("gnuplot -persistent", "w");
    #endif

    if (!gnuplotPipe) {
        cerr << "Error: No se pudo abrir Gnuplot. Asegurate de tenerlo instalado." << endl;
        return;
    }


    fprintf(gnuplotPipe, "set title 'Evolucion del Error en el Entrenamiento'\n");
    fprintf(gnuplotPipe, "set xlabel 'Iteration'\n");
    fprintf(gnuplotPipe, "set ylabel 'Error'\n");
    fprintf(gnuplotPipe, "set grid\n");
    

    fprintf(gnuplotPipe, "plot '-' with lines lw 2 linecolor rgb 'red' title 'Error'\n");


    for (size_t i = 0; i < historial_error.size(); ++i) {
        fprintf(gnuplotPipe, "%zu %f\n", i, historial_error[i]);
    }

 
    fprintf(gnuplotPipe, "e\n");

    fflush(gnuplotPipe);

    #ifdef _WIN32
        _pclose(gnuplotPipe);
    #else
        pclose(gnuplotPipe);
    #endif
}
int main(){
    vector<double> errores;
    srand(time(nullptr));
    double salida;

    Neurona_1w neurona;
    TrainData_1w traindata;

    for( int i = 0; i < 20000; i++){
        
        double random_input = rand() % 30;
        double correct_ouput = celsius2farenheit(random_input);
        traindata = neurona.train(random_input, correct_ouput);
        errores.push_back(traindata.error);
        cout<< "La conversion de "<<random_input<<" celsius a Farenheit resulta en: "<<correct_ouput<<endl;
        cout <<"La neurona piensa que son: "<< traindata.output<<endl;
        cout << "El error ha sido de : "<< traindata.error<<endl;
        cout << "Ha ajustado el Peso en: "<<traindata.w_change<<endl;
        cout << "Ha ajustado el Sesgo en: "<<traindata.b_change<<endl;
    
        cout << "Entrenamiento numero: "<<i<<endl;

    }
    graficar_error(errores);
}