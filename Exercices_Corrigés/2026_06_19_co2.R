plot(co2)
co2_train=window(co2,end=c(1989,12))
co2_test=window(co2,start=c(1990,1))
library(forecast)
library(ggplot2)
autoplot(co2_train)+
  autolayer(co2_test,series='true data')

# since we visually detect a trend and an additive seasonnal pattern:
fit1=hw(co2_train,seasonal='additive',h=96)
autoplot(co2_train)+
  autolayer(co2_test,series='true data')+
  autolayer(fit1,series='forecast',PI = FALSE)
# it look like very accurate
accuracy(fit1)
# MAPE is 0.067 => 0.067 percentage of error => very very small. 

# can we try antoher model ? May be a damped model
fit2=hw(co2_train,seasonal='additive',damped = TRUE,h=96)
autoplot(co2_train)+
  autolayer(co2_test,series='true data')+
  autolayer(fit1,series='HW add seas',PI = FALSE)+
  autolayer(fit2,series='HW add seas + damping',PI = FALSE)
# it is not a good idea

# finally, we can use the best model for the final forecat
fit=hw(co2,seasonal='additive',h=120)
autoplot(co2)+
  autolayer(fit)
