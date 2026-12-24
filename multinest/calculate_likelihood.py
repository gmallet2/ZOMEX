import numpy as np

def calc_likelihood_HR(data,model,std,number,like_type):
    """
    Input : 
        -> data : a list of data arrays. Each item of the list is the data from an order (range of wl) ;
        -> model : list the same size as data, for the model. 
        -> std : dispersion the same size as data.
        number
        -> like_type : "Brogi", "Gibson", "Gibson_global" and "Gibson_transit" ;
        return : likelihood value, sum of all the likelihoods of the different orders ;
    """
    data = [np.asarray(x, dtype=float) for x in data]
    model = [np.asarray(x, dtype=float) for x in model]
    std = [np.asarray(x, dtype=float) for x in std]
    n = len(data)
    if not (len(model) == len(std) == n):
        raise ValueError("data, model and std must contain the same number of CCFs")


    if like_type=="Brogi":
        like = np.zeros(n)
        for i  in range(n):
            N = len(data[i])
            sf  = np.var(data[i])
            sg  = np.var(model[i])

            dat = data[i]-np.mean(data[i])
            mod = model[i]-np.mean(model[i])
            Rs = 1./N*np.sum(dat*mod)
            like[i]= -N/2.*np.log(sf+sg-2.*Rs)
        liketot=np.sum(like)
    
    elif like_type=="Gibson":
        like = np.zeros(n)
        for i  in range(n):
            N = len(data[i])
            dat = data[i]-np.mean(data[i])
            mod = model[i]-np.mean(model[i])
            tolog = np.sum((dat-mod)**2/std[i]**2)/N
            if tolog<=0.0:
                print(tolog)
            like[i]= -N/2.*(np.log(tolog))
        liketot=np.sum(like)
            
    elif like_type == "Gibson_global":
        like = np.zeros(n)
        Ntot = 0
        for i  in range(n):
            N = len(data[i])
            Ntot += N
            dat = data[i]-np.mean(data[i])
            mod = model[i]-np.mean(model[i])
            like[i] = np.sum((dat-mod)**2/std[i]**2)
            if like[i]<=0.0:
                print(i)
                exit()
            
        liketot= -Ntot/2.*(np.log(np.sum(like)/Ntot))
                
    elif like_type == "Gibson_transit":
        liketot = 0
        k = 0
        for j in range(len(number)):
            Ntot = 0
            like = np.zeros(number[j])
            for i  in range(number[j]):       
                N = len(data[k])
                Ntot += N
                dat = data[i]-np.mean(data[i])
                mod = model[i]-np.mean(model[i])
                like[i] = np.sum((dat-mod)**2/std[k]**2)
                if like[i]<=0.0:
                    print(i)
                    exit()
                k+=1
            liketot += -Ntot/2.*(np.log(np.sum(like)/Ntot))

    return liketot        