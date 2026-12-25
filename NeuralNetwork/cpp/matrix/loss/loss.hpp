#pragma once

#include "../common.h"

#ifndef LOSS_HUBER_DELTA
#define LOSS_HUBER_DELTA 1.0
#endif

typedef double (*loss_fn)(const double *pred, const double *target, int n);
typedef void (*loss_grad_fn)(const double *pred, const double *target,
                             double *grad_out, int n);

typedef enum _loss_functions {
    LOSS_MEAN_SQUARED_ERROR = 0,
    LOSS_MEAN_ABSOLUTE_ERROR,
    LOSS_HUBER_SMOOTH_L1,
    LOSS_BINARY_CROSS_ENTROPY
} loss_functions;

double loss_mean_squared_error(const double *pred, const double *target, int n);
double loss_mean_absolute_error(const double *pred, const double *target, int n);
double loss_huber_smooth_l1(const double *pred, const double *target, int n);
double loss_binary_cross_entropy(const double *pred, const double *target, int n);

void loss_grad_mean_squared_error(const double *pred, const double *target,
                                  double *grad_out, int n);
void loss_grad_mean_absolute_error(const double *pred, const double *target,
                                  double *grad_out, int n);
void loss_grad_huber_smooth_l1(const double *pred, const double *target,
                               double *grad_out, int n);
void loss_grad_binary_cross_entropy(const double *pred, const double *target,
                                   double *grad_out, int n);