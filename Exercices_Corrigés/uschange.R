library(fpp2)
library(ggplot2)
library(forecast)

# ============= income ================
inc=uschange[,"Income"]
inc_train=window(inc,end=c(2012,4))
inc_test=window(inc,start=c(2013,1))
ggtsdisplay(inc_train)

# no trend, no seasonal pattern, no autocorrelation
Box.test(inc_train)
#X-squared = 0.53899, df = 1, p-value = 0.4628

# no ARIMA models are useful, the only forecasting method 
# which we can use is ses

# tmp=HoltWinters(inc_train,alpha=NULL,beta=FALSE,gamma=FALSE)
# fit=forecast(tmp,h=16)
fit=ses(inc_train,h=4*4) # from the forecast package
autoplot(inc_train,series="income train set")+
  autolayer(inc_test,series="income test set")+
  autolayer(fit,series="ses forecast",PI=FALSE)


# ============= income ================
unemp=uschange[,"Unemployment"]
unemp_train=window(unemp,end=c(2012,4))
unemp_test=window(unemp,start=c(2013,1))
ggtsdisplay(unemp_train)

#there is some auto_correlation
Box.test(unemp_train)
# X-squared = 49.567, df = 1, p-value = 1.917e-12

## Exponential Smoothing
fit1=ses(unemp_train,h=4*4) # from the forecast package

## SARIMA auto
mod2=auto.arima(unemp_train)
summary(mod2)
fit2=forecast(mod2,h=16)


autoplot(unemp_test,series="true data")+
  autolayer(fit1,series="ses forecast",PI=FALSE)+
  autolayer(fit2,series="auto.arima forecast",PI=FALSE)

## manual selectiuon of SARIMA orders
ggtsdisplay(unemp_train)
# may an AR8, or an MA11
ar8=Arima(unemp_train,order=c(8,0,0))
ma11=Arima(unemp_train,order=c(0,0,11))
checkresiduals(ar8) # => uncorrelated residuals, model ok
#Q* = 5.532, df = 3, p-value = 0.1367
checkresiduals(ma11)  # => uncorrelated residuals, model ok
# Q* = 4.1759, df = 3, p-value = 0.2431
# we can use AIC to select the best one (we could also use the test set..)
AIC(ar8)
#[1] 89.21675
AIC(ma11)
#[1] 85.00057
# the best one is ma11, I will use it for the forecast
fit3=forecast(ma11,h=16)
autoplot(unemp_test,series="true data")+
  autolayer(fit1,series="ses forecast",PI=FALSE)+
  autolayer(fit2,series="auto.arima forecast",PI=FALSE)+
  autolayer(fit3,series="manual arima forecast",PI=FALSE)

# what is the best one ? We will compute the MAPE
accuracy(fit1,unemp_test)
accuracy(fit2,unemp_test)
accuracy(fit3,unemp_test)
# The best one is simple exponential model !

