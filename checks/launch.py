"""Default to isolated offline configuration before importing the app."""
if __name__=="__main__":
    import os
    os.environ["ASKDATA_OFFLINE"]="1"
    from paired.offline import main
    main()
